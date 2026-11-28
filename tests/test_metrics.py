import pytest

from captcha_ocr.metrics import edit_distance, ocr_metrics, regression_metrics


def test_exact_character_cer_metrics():
    result = ocr_metrics(["0123456789", "ABCDEFGHIJ"], ["0123456789", "aBCDEFGHIJ"])
    assert result["exact_match"] == 0.5
    assert result["character_accuracy"] == 0.95
    assert result["CER"] == 0.05
    assert result["samples"] == 2 and result["characters"] == 20


def test_edit_distance_insertion_deletion_not_hamming():
    assert edit_distance("abc", "abxc") == 1
    assert edit_distance("abc", "ac") == 1
    assert edit_distance("0123456789", "1234567890") == 2
    result = ocr_metrics(["0123456789"], ["1234567890"])
    assert result["character_accuracy"] == 0
    assert result["CER"] == 0.2


def test_r2_negative_and_constant_target():
    result = regression_metrics([0, 1, 2], [2, 1, 0])
    assert result["R2"] == result["NSE"] == -3
    assert regression_metrics([1, 1], [1, 2])["R2"] is None


@pytest.mark.parametrize("truth,pred", [([], []), (["0123456789"], []),
                                        (["0123456789"], ["<SOS>12345"])])
def test_invalid_evaluation_is_not_filtered(truth, pred):
    with pytest.raises(ValueError):
        ocr_metrics(truth, pred)
