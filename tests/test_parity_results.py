"""Returned parity evidence must bind aliases, references and actual file IDs."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('parity_results', ROOT/'scripts/analyze_parity_results.py')
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_fixed_mapping_is_balanced_stable_and_refuses_test_or_incomplete_reference():
    frame = pd.DataFrame([{'image_id':f'train:{label}:{i}', 'label':label, 'split':'val'}
                          for label in (0,1) for i in range(5)])
    reference = pd.DataFrame({'image_id':frame.image_id, 'annotation':'authentic'})
    selected, expected = tool.fixed_mapping(frame, reference, 4)
    again, repeated = tool.fixed_mapping(frame.sample(frac=1,random_state=1), reference, 4)
    assert list(selected.image_id)==list(again.image_id)
    assert selected.label.tolist()==[0,0,1,1]
    pd.testing.assert_frame_equal(expected,repeated)
    with pytest.raises(ValueError,match='validation'):
        tool.fixed_mapping(frame.assign(split='test'),reference,4)
    with pytest.raises(ValueError,match='exactly'):
        tool.fixed_mapping(frame,reference.iloc[:-1],4)
    with pytest.raises(ValueError,match='even'):
        tool.fixed_mapping(frame,reference,3)


def test_reports_reject_changed_csv_hash_ids_and_aggregates():
    report = {'kind':'deployment_parity_not_accuracy','actual_sha256':'expected',
              'n_images':2,'exact_instances':1,'detection_disagreements':0,'mean_union_IoU':.95,
              'images':[{'case_id':'a','same_instances':True,'same_detection':True,'union_IoU':1.},
                        {'case_id':'b','same_instances':False,'same_detection':True,'union_IoU':.9}]}
    tool.validate_report(report,'expected',{'a','b'},2)
    with pytest.raises(ValueError,match='hash'):
        tool.validate_report(report,'changed',{'a','b'},2)
    with pytest.raises(ValueError,match='identity'):
        tool.validate_report(report,'expected',{'a','c'},2)
    with pytest.raises(ValueError,match='aggregate'):
        tool.validate_report({**report,'mean_union_IoU':.1},'expected',{'a','b'},2)


def test_compact_does_not_inflate_nonempty_iou_with_empty_authentic_predictions():
    report = {'exact_instances':1,'detection_disagreements':0,'mean_union_IoU':.9,
              'images':[{'reference_instances':0,'actual_instances':0,'union_IoU':1.},
                        {'reference_instances':2,'actual_instances':2,'union_IoU':.8}]}
    result=tool.compact(report)
    assert result['mean_union_IoU_nonempty']==.8 and result['nonempty_images']==1
    assert result['instance_count_disagreements']==0
