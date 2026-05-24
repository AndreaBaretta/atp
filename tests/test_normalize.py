from atp.normalize import canonicalize_lean_text, canonicalize_proof_text, hash_canonical_text


def test_whitespace_only_differences_hash_identically() -> None:
    left = canonicalize_lean_text("theorem foo   :   True := by\n  trivial")
    right = canonicalize_lean_text(" theorem foo : True := by \n trivial ")
    assert left == right
    assert hash_canonical_text(left) == hash_canonical_text(right)


def test_semantically_different_statements_do_not_collide() -> None:
    left = canonicalize_lean_text("theorem foo : True := by trivial")
    right = canonicalize_lean_text("theorem foo : False := by contradiction")
    assert hash_canonical_text(left) != hash_canonical_text(right)


def test_raw_proof_canonicalization_removes_noise() -> None:
    proof = "by\n  rfl\n-- EOF\n"
    assert canonicalize_proof_text(proof) == "by rfl"
