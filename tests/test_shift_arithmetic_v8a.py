from phasenav_telescope.shift_arithmetic_v8a import is_prime, v2, shift_record, reference_shift_audit


def test_reference_prime_labels():
    assert is_prime(19)
    assert is_prime(53)
    assert not is_prime(8)
    assert not is_prime(56)


def test_reference_2adic_structure():
    assert v2(8) == 3
    assert v2(56) == 3
    assert v2(19) == 0
    assert v2(53) == 0


def test_shift8_and_56_are_additive_inverses_mod64():
    assert shift_record(8)['additive_inverse'] == 56
    assert shift_record(56)['additive_inverse'] == 8


def test_53_is_generated_by_8_minus_19_mod64():
    assert (8 - 19) % 64 == 53


def test_audit_is_exact_arithmetic_only():
    out = reference_shift_audit()
    assert out['status'] == 'EXACT_ARITHMETIC_ONLY'
    assert out['relations']['56_is_minus_8_mod_64']
    assert out['relations']['53_is_8_minus_19_mod_64']
    assert out['relations']['19_and_53_are_prime']
    assert out['relations']['generated_from_8_and_19'] == {'8': 8, '56': 56, '19': 19, '53': 53}
    assert 'No causal, physical, spectral, or prime-generation mechanism is asserted' in out['claim_boundary']
