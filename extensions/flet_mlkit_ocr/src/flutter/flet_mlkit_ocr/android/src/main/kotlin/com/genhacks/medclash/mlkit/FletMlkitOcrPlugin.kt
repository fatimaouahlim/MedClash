package com.genhacks.medclash.mlkit

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.MediaStore
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.PluginRegistry
import java.io.File

/**
 * Native Android plugin providing offline OCR via Google ML Kit Bundled Latin model
 * (com.google.mlkit:text-recognition:16.0.1) and camera capture with runtime permissions.
 */
class FletMlkitOcrPlugin :
    FlutterPlugin,
    MethodChannel.MethodCallHandler,
    ActivityAware,
    PluginRegistry.ActivityResultListener,
    PluginRegistry.RequestPermissionsResultListener {

    private lateinit var channel: MethodChannel
    private var activity: Activity? = null
    private var binding: ActivityPluginBinding? = null
    private var pendingCameraResult: MethodChannel.Result? = null
    private var pendingPhotoFile: File? = null

    private val recognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    override fun onAttachedToEngine(flutterPluginBinding: FlutterPlugin.FlutterPluginBinding) {
        channel = MethodChannel(flutterPluginBinding.binaryMessenger, "flet_mlkit_ocr")
        channel.setMethodCallHandler(this)
    }

    override fun onDetachedFromEngine(flutterPluginBinding: FlutterPlugin.FlutterPluginBinding) {
        channel.setMethodCallHandler(null)
        try {
            recognizer.close()
        } catch (_: Exception) {
        }
    }

    override fun onAttachedToActivity(activityBinding: ActivityPluginBinding) {
        activity = activityBinding.activity
        binding = activityBinding
        activityBinding.addActivityResultListener(this)
        activityBinding.addRequestPermissionsResultListener(this)
    }

    override fun onDetachedFromActivityForConfigChanges() {
        detachActivity()
    }

    override fun onReattachedToActivityForConfigChanges(activityBinding: ActivityPluginBinding) {
        onAttachedToActivity(activityBinding)
    }

    override fun onDetachedFromActivity() {
        detachActivity()
    }

    private fun detachActivity() {
        binding?.removeActivityResultListener(this)
        binding?.removeRequestPermissionsResultListener(this)
        binding = null
        activity = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "is_bundled_model_ready" -> {
                result.success(
                    mapOf(
                        "ok" to true,
                        "bundled" to true,
                        "artifact" to "com.google.mlkit:text-recognition:16.0.1"
                    )
                )
            }
            "recognize_text" -> {
                val imagePath = call.argument<String>("image_path")
                if (imagePath.isNullOrBlank()) {
                    result.success(
                        mapOf(
                            "ok" to false,
                            "error_code" to "INVALID_IMAGE_PATH",
                            "error_message" to "Chemin d'image invalide."
                        )
                    )
                    return
                }
                val uri: Uri = if (imagePath.startsWith("content://") || imagePath.startsWith("file://")) {
                    Uri.parse(imagePath)
                } else {
                    val file = File(imagePath)
                    if (!file.exists()) {
                        result.success(
                            mapOf(
                                "ok" to false,
                                "error_code" to "IMAGE_NOT_FOUND",
                                "error_message" to "Image introuvable : $imagePath"
                            )
                        )
                        return
                    }
                    Uri.fromFile(file)
                }
                val act = activity
                if (act == null) {
                    result.success(
                        mapOf(
                            "ok" to false,
                            "error_code" to "NO_ACTIVITY",
                            "error_message" to "Activité Android indisponible."
                        )
                    )
                    return
                }
                try {
                    val image = InputImage.fromFilePath(act, uri)
                    recognizer.process(image)
                        .addOnSuccessListener { visionText ->
                            result.success(
                                mapOf(
                                    "ok" to true,
                                    "text" to visionText.text
                                )
                            )
                        }
                        .addOnFailureListener { exc ->
                            result.success(
                                mapOf(
                                    "ok" to false,
                                    "error_code" to "MLKIT_FAILURE",
                                    "error_message" to (exc.localizedMessage ?: "Échec de reconnaissance ML Kit.")
                                )
                            )
                        }
                } catch (exc: Exception) {
                    result.success(
                        mapOf(
                            "ok" to false,
                            "error_code" to "IMAGE_DECODE_ERROR",
                            "error_message" to (
                                exc.localizedMessage
                                    ?: "Impossible de décoder l'image."
                            )
                        )
                    )
                }
            }
            "capture_image" -> startCameraCapture(result)
            else -> result.notImplemented()
        }
    }

    private fun startCameraCapture(result: MethodChannel.Result) {
        val act = activity
        if (act == null) {
            result.success(
                mapOf(
                    "ok" to false,
                    "path" to null,
                    "error_code" to "NO_ACTIVITY",
                    "error_message" to "Activité Android indisponible."
                )
            )
            return
        }
        if (pendingCameraResult != null) {
            result.success(
                mapOf(
                    "ok" to false,
                    "path" to null,
                    "error_code" to "CAMERA_BUSY",
                    "error_message" to "Une capture caméra est déjà en cours."
                )
            )
            return
        }
        pendingCameraResult = result
        val hasPermission = ContextCompat.checkSelfPermission(
            act,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasPermission) {
            ActivityCompat.requestPermissions(
                act,
                arrayOf(Manifest.permission.CAMERA),
                REQUEST_CAMERA_PERMISSION
            )
            return
        }
        launchCameraIntent(act)
    }

    private fun launchCameraIntent(act: Activity) {
        val cb = pendingCameraResult ?: return
        val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
        val cacheDir = File(act.cacheDir, "medclash_ocr")
        cacheDir.mkdirs()
        val photoFile = File.createTempFile("scan_", ".jpg", cacheDir)
        pendingPhotoFile = photoFile
        // Flet's application manifest owns the only FileProvider.  Its authority
        // is applicationId.provider (for example com.genhacks.medclash.medclash.provider).
        val authority = "${act.packageName}.provider"
        val photoUri: Uri = FileProvider.getUriForFile(act, authority, photoFile)
        intent.putExtra(MediaStore.EXTRA_OUTPUT, photoUri)
        intent.addFlags(
            Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION
        )
        try {
            act.startActivityForResult(intent, REQUEST_IMAGE_CAPTURE)
        } catch (exc: Exception) {
            pendingPhotoFile?.delete()
            pendingPhotoFile = null
            pendingCameraResult = null
            cb.success(
                mapOf(
                    "ok" to false,
                    "path" to null,
                    "error_code" to "CAMERA_LAUNCH_ERROR",
                    "error_message" to "Impossible de lancer l'application caméra."
                )
            )
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ): Boolean {
        if (requestCode != REQUEST_CAMERA_PERMISSION) return false
        val act = activity
        val cb = pendingCameraResult ?: return true
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        if (granted && act != null) {
            launchCameraIntent(act)
        } else {
            pendingCameraResult = null
            cb.success(
                mapOf(
                    "ok" to false,
                    "path" to null,
                    "error_code" to "CAMERA_PERMISSION_DENIED",
                    "error_message" to "Permission caméra refusée."
                )
            )
        }
        return true
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQUEST_IMAGE_CAPTURE) return false
        val cb = pendingCameraResult ?: return true
        pendingCameraResult = null
        val photoFile = pendingPhotoFile
        pendingPhotoFile = null
        if (
            resultCode == Activity.RESULT_OK &&
            photoFile != null &&
            photoFile.exists() &&
            photoFile.length() > 0
        ) {
            cb.success(mapOf("ok" to true, "path" to photoFile.absolutePath))
        } else {
            photoFile?.delete()
            cb.success(
                mapOf(
                    "ok" to false,
                    "path" to null,
                    "error_code" to "CAMERA_CANCELLED",
                    "error_message" to "Capture photo annulée."
                )
            )
        }
        return true
    }

    companion object {
        private const val REQUEST_CAMERA_PERMISSION = 4101
        private const val REQUEST_IMAGE_CAPTURE = 4102
    }
}
