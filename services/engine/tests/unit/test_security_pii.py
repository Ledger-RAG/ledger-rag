import pytest

from ledger_rag.security.pii import (
    PiiKind,
    PiiMode,
    PiiPolicy,
    PiiRedactor,
    aba_checksum_valid,
    iban_valid,
    luhn_valid,
)

redactor = PiiRedactor()


@pytest.mark.parametrize(
    ("text", "kind", "marker"),
    [
        ("Applicant SSN 078-05-1120 on file", "ssn", "078-05-1120"),
        ("ssn: 078 05 1120.", "ssn", "078 05 1120"),
        ("Social Security number 078051120 was supplied", "ssn", "078051120"),
        ("Employer EIN 12-3456789 for the trust", "ein", "12-3456789"),
        ("Card 4111 1111 1111 1111 expires", "credit_card", "4111 1111 1111 1111"),
        ("pan 5555555555554444", "credit_card", "5555555555554444"),
        ("amex 3782-822463-10005", "credit_card", "3782-822463-10005"),
        ("Wire to GB82WEST12345698765432 today", "iban", "GB82WEST12345698765432"),
        ("IBAN DE89 3704 0044 0532 0130 00.", "iban", "DE89 3704 0044 0532 0130 00"),
        ("ABA routing number: 021000021", "aba_routing", "021000021"),
        ("write to jane.doe+tax@gmail.com now", "email", "jane.doe+tax@gmail.com"),
        ("call (212) 555-0147 please", "phone", "(212) 555-0147"),
        ("call 212-555-0147", "phone", "212-555-0147"),
        ("call +1 212 555 0147", "phone", "+1 212 555 0147"),
        ("call +44 20 7946 0958", "phone", "+44 20 7946 0958"),
        ("phone 212 555 0147 ext 3", "phone", "212 555 0147"),
        ("Fax: 212 555 0147", "phone", "212 555 0147"),
        ("Wire to gb82west12345698765432 today", "iban", "gb82west12345698765432"),
        ("IBAN de89 3704 0044 0532 0130 00.", "iban", "de89 3704 0044 0532 0130 00"),
        ("IBAN De89 3704 0044 0532 0130 00.", "iban", "De89 3704 0044 0532 0130 00"),
    ],
)
def test_detects_each_kind(text: str, kind: str, marker: str) -> None:
    result = redactor.process(text)
    assert result.counts == {kind: 1}
    assert marker not in result.text
    assert f"[REDACTED:{kind.upper()}]" in result.text


@pytest.mark.parametrize(
    "text",
    [
        "Revenue was $1,234,567,890 versus $987,654,321 (up 12.5%).",
        "Net income $4,111,111,111,111,111 total, $4111111111111111 gross",
        "CIK 0000320193 filed accession 0000320193-23-000106 for FY2023.",
        "Apple (AAPL) ISIN US0378331005 CUSIP 037833100 SEDOL 2046251.",
        "Fiscal years 2019-2020 and 2021 2022 2023 2024 were reviewed.",
        "Operating margin 123-45% and ratio 12-3456789.5x",
        "Account ID 1234567890 and order 98765432101234 settled.",
        "EPS of $12.34567 and 021000021 shares outstanding",
        "Shares 411111111111111111 reported as 4,111,111,111,111",
        "Range 212-555-0147% growth",
        "Q3 2023 revenue grew 1234567890.12 million",
        "Order 000-12-3456 and 666-12-3456 and 900-12-3456",
        "Filing 0001-23-4567 and 12-34567890",
        "Total 9,780,000,000,000,001",
    ],
)
def test_preserves_financial_figures(text: str) -> None:
    result = redactor.process(text)
    assert result.text == text
    assert result.counts == {}


def test_card_requires_luhn_and_brand() -> None:
    assert redactor.process("4111 1111 1111 1112").counts == {}
    assert redactor.process("1234 5678 9012 3456").counts == {}
    assert redactor.process("4111111111111111").counts == {"credit_card": 1}


def test_aba_needs_cue_and_checksum() -> None:
    assert redactor.process("021000021").counts == {}
    assert redactor.process("routing 021000022").counts == {}
    assert redactor.process("routing 021000021").counts == {"aba_routing": 1}


def test_ein_prefix_validation() -> None:
    assert redactor.process("07-1234567").counts == {}
    assert redactor.process("12-3456789").counts == {"ein": 1}


def test_iban_checksum_and_isin_not_confused() -> None:
    assert redactor.process("GB82WEST12345698765433").counts == {}
    assert redactor.process("US0378331005 GB0002634946").counts == {}


def test_multiple_and_adjacent_spans_with_counts_only() -> None:
    text = "SSN 078-05-1120, SSN 078-05-1121, mail a@b.io; card 4111111111111111."
    result = redactor.process(text)
    assert result.counts == {"ssn": 2, "email": 1, "credit_card": 1}
    assert result.total == 4
    assert result.changed
    assert "078" not in result.text
    assert "4111" not in result.text


def test_email_domain_allowlist() -> None:
    policy = PiiPolicy(allow_email_domains=frozenset({"apple.com"}))
    result = PiiRedactor(policy).process("ir@Apple.com or me@example.org")
    assert result.counts == {"email": 1}
    assert "ir@Apple.com" in result.text
    assert "me@example.org" not in result.text


def test_kind_filter_and_custom_placeholder() -> None:
    policy = PiiPolicy(kinds=frozenset({PiiKind.EMAIL}), placeholder="<{kind}>")
    result = PiiRedactor(policy).process("a@b.io 078-05-1120")
    assert result.text == "<EMAIL> 078-05-1120"


def test_invalid_placeholder_fails_at_construction() -> None:
    with pytest.raises(KeyError):
        PiiPolicy(placeholder="{nope}")


def test_off_mode_is_passthrough() -> None:
    result = PiiRedactor(PiiPolicy(mode=PiiMode.OFF)).process("078-05-1120")
    assert result.text == "078-05-1120"
    assert result.counts == {}


def test_block_mode_withholds_text() -> None:
    blocker = PiiRedactor(PiiPolicy(mode=PiiMode.BLOCK))
    result = blocker.process("my ssn is 078-05-1120")
    assert result.blocked
    assert result.text == ""
    assert not result.changed


def test_count_does_not_rewrite() -> None:
    assert redactor.count("a@b.io and 212-555-0147") == {"email": 1, "phone": 1}


def test_scan_limit() -> None:
    with pytest.raises(ValueError, match="scan limit"):
        redactor.process("x" * 1_000_001)


def test_validators() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert not luhn_valid("abc")
    assert aba_checksum_valid("021000021")
    assert not aba_checksum_valid("991000021")
    assert iban_valid("DE89370400440532013000")
    assert not iban_valid("DE89370400440532013001")
    assert not iban_valid("ZZ89370400440532013000")


def test_linear_time_on_hostile_input() -> None:
    hostile = "1 " * 200_000 + "a" * 200_000 + "@" * 1000
    assert redactor.process(hostile).counts == {}


@pytest.mark.parametrize(
    "text",
    [
        "Net sales 394 328 3654",
        "Table: 365 817 1234 rows",
        "Revenue was 212 555 0147 thousand",
    ],
)
def test_bare_space_separated_digit_groups_are_not_phones(text: str) -> None:
    assert redactor.process(text).counts == {}


def test_email_allowlist_is_case_insensitive_for_the_policy_too() -> None:
    policy = PiiPolicy(allow_email_domains=frozenset({"Apple.COM"}))
    assert policy.allow_email_domains == frozenset({"apple.com"})
    assert PiiRedactor(policy).process("ir@apple.com").counts == {}


@pytest.mark.parametrize(
    "row",
    [
        "Net sales 394 32 3654",
        "2023 412 35 2022 398",
        "Change +12.50 10.25 11.75 9.80 percent",
        "Organic growth +5.20 2023 2022",
        "Loss (125) 340 2019",
        "Delta +120 340 2023 2022",
    ],
)
def test_table_figures_are_not_redacted(row: str) -> None:
    assert PiiRedactor().process(row).text == row


@pytest.mark.parametrize(
    "text",
    [
        "SSN 078 05 1120",
        "078-05-1120",
        "+44 20 7946 0958",
        "+1 415-555-2671",
        "+1.415.555.2671",
        "(415) 555-2671",
        "call (415) 555 2671",
    ],
)
def test_real_identifiers_are_still_redacted(text: str) -> None:
    assert PiiRedactor().process(text).total == 1
