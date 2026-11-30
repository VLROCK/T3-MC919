"""Pinned, CPU-only text detector and native coordinate integration contracts."""
from pathlib import Path

import cv2
import numpy as np
import pytest

import forgery.text_regions as text
import forgery.matching_v2 as matching


def test_db_missing_or_changed_weights_fail_without_network(tmp_path, monkeypatch):
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Runtime may not download")))
    with pytest.raises(FileNotFoundError, match="cache_text_detector"):
        text.detect_text_regions(np.zeros((100, 200), np.uint8), {"text_model_path": str(tmp_path/'missing.onnx')})
    path = tmp_path/'invalid.onnx'; path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="size/SHA256"):
        text.check_cached_text_model({"text_model_path": str(path)})
    with pytest.raises(ValueError, match="pinned generic"):
        text.configuration({"text_model_sha256": "0"*64})


def test_db_model_uses_official_input_params_and_cpu(monkeypatch, tmp_path):
    calls = []
    class Fake:
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))
    monkeypatch.setattr(text, "check_cached_text_model", lambda cfg: {})
    monkeypatch.setattr(text.cv2.dnn, "readNet", lambda path: "network")
    monkeypatch.setattr(text.cv2, "dnn_TextDetectionModel_DB", lambda network: Fake())
    text._detector.cache_clear()
    text._detector(str(tmp_path/'model.onnx'), text.MODEL_BYTES, 1, 736, .3, .5, 200, 2.)
    assert ('setPreferableBackend', (cv2.dnn.DNN_BACKEND_OPENCV,)) in calls
    assert ('setPreferableTarget', (cv2.dnn.DNN_TARGET_CPU,)) in calls
    assert ('setInputParams', (1./255., (736, 736), (122.67891434,116.66876762,104.00698793),False,False)) in calls
    text._detector.cache_clear()


def test_detector_converts_rgb_to_bgr_and_reprojects_native_boxes(tmp_path, monkeypatch):
    path=tmp_path/'model.onnx'; path.touch()
    observed=[]
    class Fake:
        def detect(self, image):
            observed.append(image)
            return np.array([[[10,20],[30,20],[30,40],[10,40]]], np.int32), np.array([.9])
    monkeypatch.setattr(text, "_detector", lambda *args: Fake())
    image=np.zeros((640,1280,3), np.uint8);image[...,0]=255
    mask,boxes=text.detect_text_regions(image,{'text_model_path':str(path),'text_model_input':320,'text_box_padding':0})
    assert observed[0].shape==(320,320,3) and np.all(observed[0][...,2]==255)
    assert boxes==[[40,40,121,81]]
    assert mask.shape==(640,1280) and mask[50,60] and not mask[10,10]


def test_db_text_detection_receives_native_crop_not_sift_resized_view(monkeypatch):
    captured=[]
    def fake(image, config):
        captured.append(image.shape)
        mask=np.zeros(image.shape[:2],bool);mask[30:50,20:100]=True
        return mask,[[20,30,100,50]]
    monkeypatch.setattr(text, "detect_text_regions", fake)
    gray=np.full((1400,1600),220,np.uint8)
    box=(100,200,1300,1100)
    cfg=matching.configuration({'text_detector':'opencv_db','panel_max_side':128})
    view,sx,sy=matching._panel_view(gray,box,cfg)
    exclusion,boxes,_=matching._panel_text(gray,box,view,sx,sy,cfg)
    assert captured==[(900,1200)]
    assert exclusion.shape==view.shape and max(view.shape)==128
    assert [120,230,200,250] in boxes


def test_neural_and_classical_context_use_same_db_boxes(monkeypatch):
    def fake(image, config):
        mask=np.zeros(image.shape[:2],bool);mask[10:20,10:40]=True
        return mask,[[10,10,40,20]]
    monkeypatch.setattr(text,'detect_text_regions',fake)
    image=np.full((128,256,3),180,np.uint8)
    cfg={'panel_proposals':False,'text_detector':'opencv_db'}
    context=matching.panel_context(image,cfg)
    _,diag=matching.detect_matches_v2(image,cfg)
    assert context['text_boxes']==diag['text_boxes']
    assert 'dbnet' in diag['text_exclusion_method']


def test_db_view_budget_is_explicit(monkeypatch):
    monkeypatch.setattr(matching,'propose_regions_native',lambda *args: [(0,0,128,128),(0,0,64,64),(64,64,128,128)])
    with pytest.raises(ValueError,match='text_max_views'):
        matching.panel_context(np.zeros((128,128,3),np.uint8),{'text_detector':'opencv_db','text_max_views':1})


def test_license_and_provenance_are_present_and_pinned():
    import hashlib,json
    folder=Path(__file__).resolve().parents[1]/'vendor/text_detection_db'
    assert hashlib.sha256((folder/'LICENSE').read_bytes()).hexdigest()==text.LICENSE_SHA256
    info=json.loads((folder/'provenance.json').read_text())
    assert info['sha256']==text.MODEL_SHA256 and info['forgery_training'] is False


def test_explicit_prefetch_verifies_before_atomic_publication(tmp_path, monkeypatch):
    import hashlib,io,urllib.request
    body=b'synthetic ONNX bytes for download verification only'
    license_body=(Path(__file__).resolve().parents[1]/'vendor/text_detection_db/LICENSE').read_bytes()
    monkeypatch.setattr(text,'MODEL_BYTES',len(body))
    monkeypatch.setattr(text,'MODEL_SHA256',hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(urllib.request,'urlopen',lambda url,**kwargs:io.BytesIO(body if url==text.MODEL_URL else license_body))
    path=tmp_path/'detector.onnx'
    info=text.prefetch_text_model({'text_model_path':str(path)})
    assert path.read_bytes()==body and info['sha256']==text.MODEL_SHA256
    assert not path.with_name(path.name+'.part').exists()
    assert (tmp_path/'DBNET_LICENSE.txt').is_file()
    # A changed cached model is preserved, rather than silently overwritten.
    path.write_bytes(b'invalid')
    with pytest.raises(ValueError,match='size/SHA256'):
        text.prefetch_text_model({'text_model_path':str(path)})
    assert path.read_bytes()==b'invalid'


@pytest.mark.parametrize("input_size", [512, 736])
def test_real_dbnet_offline_forward_when_pinned_weights_cached(monkeypatch, input_size):
    path=Path(text.DEFAULT_MODEL_PATH)
    if not path.is_file():
        pytest.skip('Optional public DBNet weights are not cached; no test downloads them')
    import urllib.request
    monkeypatch.setattr(urllib.request,'urlopen',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Offline test')))
    cv2.setNumThreads(2)
    image=np.full((300,600,3),255,np.uint8)
    cv2.putText(image,'CMS Sham 12W',(30,140),cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,0,0),2)
    mask,boxes=text.detect_text_regions(image, {'text_model_input': input_size})
    assert boxes and int(mask.sum())>500 and mask.shape==image.shape[:2]
