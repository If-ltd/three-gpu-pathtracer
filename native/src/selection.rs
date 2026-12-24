use super::Result;

#[derive(Debug, PartialEq)]
pub enum Selection {
    Bvh,
    Query,
    Measure,
}

pub fn select(request: &str, available: bool, name: &str, windows: bool) -> Result<Selection> {
    use Selection::*;
    match request {
        "bvh" => Ok(Bvh),
        "ray-query" if available => Ok(Query),
        "ray-query" => Err("Ray Query unavailable".into()),
        "auto" if !available => Ok(Bvh),
        "auto" => {
            let mut words = name.split_whitespace();
            if words.next() == Some("Apple") && matches!(words.next(), Some("M1" | "M2")) {
                Ok(Bvh)
            } else if windows && name.split_whitespace().any(|word| word == "RTX") {
                Ok(Query)
            } else {
                Ok(Measure)
            }
        }
        _ => Err("Invalid backend".into()),
    }
}

#[test]
fn capability_precedes_model_and_explicit_requests_are_strict() {
    use Selection::*;
    for (name, windows, available, expected) in [
        ("NVIDIA GeForce RTX 3070", true, true, Query),
        ("NVIDIA GeForce RTX 3070", true, false, Bvh),
        ("Apple M1 Pro", false, true, Bvh),
        ("Apple M2 Max", false, true, Bvh),
        ("Apple M10", false, true, Measure),
        ("AMD Radeon", true, true, Measure),
    ] {
        assert_eq!(select("auto", available, name, windows).unwrap(), expected);
    }
    assert!(select("ray-query", false, "Apple M2", false).is_err());
    assert_eq!(select("ray-query", true, "Apple M1", false).unwrap(), Query);
}
