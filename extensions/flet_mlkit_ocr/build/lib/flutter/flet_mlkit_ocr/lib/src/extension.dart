import 'package:flet/flet.dart';
import 'package:flutter/services.dart';

class _MLKitOCRService extends FletService {
  static const MethodChannel _channel = MethodChannel('flet_mlkit_ocr');

  _MLKitOCRService({required super.control});

  @override
  void init() {
    super.init();
    control.addInvokeMethodListener(_invokeMethod);
  }

  @override
  void dispose() {
    control.removeInvokeMethodListener(_invokeMethod);
    super.dispose();
  }

  Future<dynamic> _invokeMethod(String name, dynamic args) async {
    switch (name) {
      case 'is_bundled_model_ready':
        return await _channel.invokeMethod('is_bundled_model_ready');
      case 'capture_image':
        return await _channel.invokeMethod('capture_image');
      case 'recognize_text':
        final imagePath = (args is Map) ? args['image_path']?.toString() : null;
        return await _channel.invokeMethod('recognize_text', {
          'image_path': imagePath ?? '',
        });
      default:
        throw Exception('Unknown MLKitOCRService method: $name');
    }
  }
}

class Extension extends FletExtension {
  @override
  FletService? createService(Control control) {
    switch (control.type) {
      case 'MLKitOCRService':
        return _MLKitOCRService(control: control);
      default:
        return null;
    }
  }
}
