// BodyProps holds per-body material properties used by the contact model.
// Kept in a separate buffer from Body so the 160-byte Body layout is untouched.
struct BodyProps {
    friction:           f32,
    bounce:             f32,
    rolling_resistance: f32,
    pad:                f32,
};
