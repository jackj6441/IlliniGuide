import pytest

from app.services.agent.toolbox import asked_to_avoid


@pytest.mark.parametrize(("topic", "said"), [
    ("signal processing", "DSP is too much for me"),
    ("signal processing", "Keep DSP to a minimum please"),
    ("signal processing", "signal processing? I hate it"),
    ("signal processing", "i really dont want to touch signal processing ever again"),
    ("computer vision", "want ML electives but pls no computer vision"),
    ("power electronics", "renewable energy yes, power electronics no"),
    ("lasers", "Semiconductor devices, but please keep lasers out of it"),
    ("quantum computing", "theory electives besides quantum?"),
    ("operating systems", "想选系统方向的课，但是不想碰操作系统"),
    ("machine learning", "我不想学机器学习，太卷了"),
])
def test_a_topic_the_student_turned_down(topic, said) -> None:
    assert asked_to_avoid(topic, said)


@pytest.mark.parametrize(("topic", "said"), [
    ("signal processing", "I love signal processing"),
    ("signal processing", "I love signal processing but I hate exams"),
    ("signal processing", "I have not taken ECE 210"),
    ("signal processing", "I haven't taken signal processing yet"),
    ("signal processing", "robots please, over 15 credits is fine"),
    ("distributed systems", "don't wanna miss anything good on distributed systems / cloud"),
    ("machine learning", "有没有机器学习的课"),
    ("machine learning", "我特别喜欢机器学习"),
    ("math", "what classes should i be looking at?"),
    ("medical devices", "I'm not in ECE, so would I take 205 or 210 for the circuits background?"),
])
def test_a_topic_the_student_did_not_turn_down(topic, said) -> None:
    assert not asked_to_avoid(topic, said)
