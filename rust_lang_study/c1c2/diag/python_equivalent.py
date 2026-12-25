# 별도 연구 ⑩ C1: 같은 일을 Python으로 쓴 경우. 새 종류 '라이벌'을 더해도 아무 말 없이 'Any'로 간다.
OPPOSITE = {"부부", "첩과 남편", "정혼·연인"}
def sex_rule(k): return "Opposite" if k in OPPOSITE else "Any"
print(sex_rule("라이벌"))
