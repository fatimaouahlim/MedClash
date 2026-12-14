"""Offline tests for Cloud/local/cache coordination."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from services.sync_manager import SyncManager


def cloud_result(name: str = "Cloud") -> dict[str, object]:
    """Build a minimal engine-shaped result."""
    return {
        "status": "success",
        "source": ["RxNorm", "OpenFDA"],
        "medications": [{"original_name": name}],
        "warnings": [],
        "interaction_analysis": {
            "status": "interaction_found",
            "pairs": [],
            "findings": [],
            "unsupported_pairs": [],
            "message": "Documented result.",
            "is_exhaustive": False,
        },
        "errors": [],
        "requires_user_confirmation": False,
        "is_exhaustive": False,
    }


def test_online_uses_cloud_and_caches_result(tmp_path) -> None:
    """An online request returns Cloud mode and persists the result."""
    network = Mock()
    network.is_online.return_value = True
    cloud = Mock()
    cloud.analyze_interactions.return_value = cloud_result()
    manager = SyncManager(
        network,
        cloud,
        db_path=str(tmp_path / "medclash.db"),
    )

    first = manager.analyze(["Aspirin"], ["Water"])
    second = manager.analyze(["aspirin"], ["water"])

    assert first["mode"] == "cloud"
    assert second["mode"] == "cloud"
    assert cloud.analyze_interactions.call_count == 2
    network.is_online.assert_called_with()


def test_online_passes_confirmed_identities_and_foods(tmp_path) -> None:
    """The selected RxCUI and food list reach the Cloud Engine."""
    cloud = Mock()
    cloud.analyze_interactions.return_value = cloud_result()
    manager = SyncManager(
        Mock(is_online=Mock(return_value=True)),
        cloud,
        db_path=str(tmp_path / "medclash.db"),
    )
    identities = [
        {
            "original_name": "Aspirin",
            "name": "Aspirin 325 MG Oral Tablet",
            "rxcui": "20002",
        }
    ]

    manager.analyze(
        ["Aspirin"],
        ["Caféine"],
        confirmed_identities=identities,
    )

    cloud.analyze_interactions.assert_called_once_with(
        ["Aspirin"],
        foods=["Caféine"],
        user_confirmed=True,
        confirmed_identities=identities,
    )


def test_cache_key_distinguishes_selected_rxcuis(tmp_path) -> None:
    """Different explicit RxNorm selections cannot reuse the same cache entry."""
    cloud = Mock()
    cloud.analyze_interactions.side_effect = [
        cloud_result("First"),
        cloud_result("Second"),
    ]
    manager = SyncManager(
        Mock(is_online=Mock(return_value=True)),
        cloud,
        db_path=str(tmp_path / "medclash.db"),
    )

    first = manager.analyze(
        ["Aspirin"],
        confirmed_identities=[
            {
                "original_name": "Aspirin",
                "name": "Aspirin 81 MG",
                "rxcui": "20001",
            }
        ],
    )
    second = manager.analyze(
        ["Aspirin"],
        confirmed_identities=[
            {
                "original_name": "Aspirin",
                "name": "Aspirin 325 MG",
                "rxcui": "20002",
            }
        ],
    )

    assert first["medications"][0]["original_name"] == "First"
    assert second["medications"][0]["original_name"] == "Second"
    assert cloud.analyze_interactions.call_count == 2


def test_offline_uses_local_engine(tmp_path) -> None:
    """Offline analysis prefers an available local engine."""
    network = Mock()
    network.is_online.return_value = False
    cloud = Mock()
    local = Mock()
    local.analyze_interactions.return_value = cloud_result("Local")
    manager = SyncManager(
        network,
        cloud,
        local_engine=local,
        db_path=str(tmp_path / "medclash.db"),
    )

    result = manager.analyze(["Aspirin"])

    assert result["mode"] == "local"
    assert result["medications"][0]["original_name"] == "Local"
    cloud.analyze_interactions.assert_not_called()


def test_offline_uses_cache_when_local_is_unavailable(tmp_path) -> None:
    """A cached Cloud result is available when the device is offline."""
    db_path = str(tmp_path / "medclash.db")
    online = SyncManager(
        Mock(is_online=Mock(return_value=True)),
        Mock(analyze_interactions=Mock(return_value=cloud_result("Cached"))),
        db_path=db_path,
    )
    online.analyze(["Aspirin"], ["Water"])

    offline = SyncManager(
        Mock(is_online=Mock(return_value=False)),
        Mock(),
        db_path=db_path,
    )
    result = offline.analyze(["aspirin"], ["water"])

    assert result["mode"] == "cache"
    assert result["medications"][0]["original_name"] == "Cached"


def test_cloud_failure_falls_back_to_local(tmp_path) -> None:
    """A Cloud timeout switches to the local engine."""
    network = Mock()
    network.is_online.return_value = True
    cloud = Mock()
    cloud.analyze_interactions.side_effect = TimeoutError("offline")
    local = Mock()
    local.analyze_interactions.return_value = cloud_result("Local")
    manager = SyncManager(
        network,
        cloud,
        local_engine=local,
        db_path=str(tmp_path / "medclash.db"),
    )

    result = manager.analyze(["Aspirin"])

    assert result["mode"] == "local"


def test_cloud_error_falls_back_to_cache(tmp_path) -> None:
    """An explicit Cloud error does not prevent cached fallback."""
    db_path = str(tmp_path / "medclash.db")
    cloud = Mock()
    cloud.analyze_interactions.return_value = cloud_result("Cached")
    manager = SyncManager(
        Mock(is_online=Mock(return_value=True)),
        cloud,
        db_path=db_path,
    )
    manager.analyze(["Aspirin"])

    cloud.analyze_interactions.return_value = {
        "status": "error",
        "errors": [{"stage": "network", "code": "network_error"}],
    }
    offline = SyncManager(
        Mock(is_online=Mock(return_value=True)),
        cloud,
        db_path=db_path,
    )
    result = offline.analyze(["aspirin"])

    assert result["mode"] == "cache"


def test_offline_without_local_or_cache_returns_clear_error(tmp_path) -> None:
    """No available source produces an explicit offline error."""
    manager = SyncManager(
        Mock(is_online=Mock(return_value=False)),
        Mock(),
        db_path=str(tmp_path / "medclash.db"),
    )

    result = manager.analyze(["Aspirin"])

    assert result["status"] == "error"
    assert result["mode"] == "cache"
    assert result["errors"][0]["code"] == "offline_no_local_data"
    assert "Hors-ligne" in result["errors"][0]["message"]


def test_concurrent_cache_writes_are_thread_safe(tmp_path) -> None:
    """Concurrent analyses produce one valid cache row and timestamp."""
    db_path = str(tmp_path / "medclash.db")
    manager = SyncManager(
        Mock(is_online=Mock(return_value=True)),
        Mock(analyze_interactions=Mock(return_value=cloud_result())),
        db_path=db_path,
    )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda index: manager.analyze([f"Medication {index % 2}"]),
                range(16),
            )
        )

    assert all(result["mode"] == "cloud" for result in results)
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT cache_key, result_json, cached_at FROM search_cache"
        ).fetchall()
    assert len(rows) == 2
    assert all(row[2] for row in rows)
