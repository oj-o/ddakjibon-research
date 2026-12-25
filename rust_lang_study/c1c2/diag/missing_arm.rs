// 별도 연구 ⑩ C1: 관계 종류를 하나 더한 뒤(라이벌 Rival) 성별 규칙을 정하지 않으면 컴파일이 멈추는지 보는 예.
// rustc --edition 2024 --crate-type lib missing_arm.rs  (일부러 실패한다)
#[derive(Clone, Copy)]
pub enum TieKind { ParentChild, Spouses, Concubine, Siblings, Betrothed, Kin, MasterServant, RulerSubject, SuperiorSubordinate, TeacherPupil, Friends, Help, Harm, Enemy, Other, Rival }
pub enum SexRule { Opposite, Any }
pub fn sex_rule(k: TieKind) -> SexRule {
    use TieKind::*;
    match k {
        Spouses | Concubine | Betrothed => SexRule::Opposite,
        ParentChild | Siblings | Kin | MasterServant | RulerSubject | SuperiorSubordinate | TeacherPupil | Friends | Help | Harm | Enemy | Other => SexRule::Any,
    }
}
