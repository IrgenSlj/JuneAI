use super::ModelProfile;

/// Tool count at or above which tools are always deferred.
const EAGER_COUNT_LIMIT: usize = 10;
/// Largest token budget for eager tool definitions.
const BUDGET_CAP: u32 = 10_000;
/// The budget is the window divided by this, up to the cap.
const WINDOW_DIVISOR: u32 = 10;
/// Core tools kept eager when tools are deferred.
const CORE_EAGER: usize = 5;
/// Results the kernel search returns.
const KERNEL_TOP_K: u8 = 5;

/// What one tool definition costs in the prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCost {
    pub name: String,
    pub tokens: u32,
    pub core: bool,
}

/// Who searches the deferred tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Search {
    /// The model calls a search tool itself.
    Model,
    /// The kernel ranks the tools and returns the best `top_k`.
    Kernel { top_k: u8 },
}

/// Which tools load now, which wait, and how the waiting ones are found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadingPlan {
    pub eager: Vec<String>,
    pub deferred: Vec<String>,
    pub search: Option<Search>,
}

/// Loads every tool when there are at most `max_eager_tools` and fewer than
/// 10 of them, and their tokens total less than the budget, the smaller of
/// 10,000 and a tenth of the window. Otherwise the first 5 core tools load,
/// the rest are deferred, and search is the model's when the profile says it
/// can search, else the kernel's. Both lists keep input order.
pub fn plan_loading(profile: &ModelProfile, tools: &[ToolCost]) -> LoadingPlan {
    let total = tools
        .iter()
        .fold(0u32, |sum, t| sum.saturating_add(t.tokens));
    let budget = BUDGET_CAP.min(profile.window / WINDOW_DIVISOR);
    if tools.len() <= usize::from(profile.max_eager_tools)
        && tools.len() < EAGER_COUNT_LIMIT
        && total < budget
    {
        return LoadingPlan {
            eager: tools.iter().map(|t| t.name.clone()).collect(),
            deferred: Vec::new(),
            search: None,
        };
    }
    let mut eager = Vec::new();
    let mut deferred = Vec::new();
    for t in tools {
        if t.core && eager.len() < CORE_EAGER {
            eager.push(t.name.clone());
        } else {
            deferred.push(t.name.clone());
        }
    }
    let search = if profile.self_search {
        Search::Model
    } else {
        Search::Kernel {
            top_k: KERNEL_TOP_K,
        }
    };
    LoadingPlan {
        eager,
        deferred,
        search: Some(search),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(window: u32, max_eager_tools: u16, self_search: bool) -> ModelProfile {
        ModelProfile {
            id: "m".into(),
            license: "x".into(),
            window,
            max_eager_tools,
            self_search,
            disable_thinking: false,
        }
    }

    fn tools(n: usize, tokens: u32, core: bool) -> Vec<ToolCost> {
        (0..n)
            .map(|i| ToolCost {
                name: format!("t{i}"),
                tokens,
                core,
            })
            .collect()
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn all_eager_under_every_limit() {
        let plan = plan_loading(&profile(100_000, 9, false), &tools(9, 100, false));
        assert_eq!(plan.eager.len(), 9);
        assert!(plan.deferred.is_empty());
        assert_eq!(plan.search, None);
    }

    #[test]
    fn deferred_over_max_eager_tools() {
        let plan = plan_loading(&profile(100_000, 3, false), &tools(4, 10, true));
        assert_eq!(plan.eager, names(&["t0", "t1", "t2", "t3"]));
        assert!(plan.deferred.is_empty());
        assert!(plan.search.is_some());
        let plan = plan_loading(&profile(100_000, 3, false), &tools(4, 10, false));
        assert!(plan.eager.is_empty());
        assert_eq!(plan.deferred.len(), 4);
    }

    #[test]
    fn deferred_at_ten_tools_even_when_max_is_twenty() {
        let plan = plan_loading(&profile(100_000, 20, false), &tools(10, 1, false));
        assert_eq!(plan.deferred.len(), 10);
        assert_eq!(plan.search, Some(Search::Kernel { top_k: 5 }));
    }

    #[test]
    fn deferred_when_total_reaches_budget() {
        let p = profile(1_000, 20, false);
        assert_eq!(plan_loading(&p, &tools(2, 49, false)).search, None);
        assert!(plan_loading(&p, &tools(2, 50, false)).search.is_some());
    }

    #[test]
    fn budget_is_capped() {
        let p = profile(1_000_000, 20, false);
        assert_eq!(plan_loading(&p, &tools(2, 4_999, false)).search, None);
        assert!(plan_loading(&p, &tools(2, 5_000, false)).search.is_some());
    }

    #[test]
    fn token_total_saturates() {
        let plan = plan_loading(&profile(u32::MAX, 20, false), &tools(3, u32::MAX, false));
        assert!(plan.search.is_some());
    }

    #[test]
    fn search_follows_self_search() {
        let t = tools(12, 1, false);
        let kernel = plan_loading(&profile(100_000, 20, false), &t);
        assert_eq!(kernel.search, Some(Search::Kernel { top_k: 5 }));
        let model = plan_loading(&profile(100_000, 20, true), &t);
        assert_eq!(model.search, Some(Search::Model));
    }

    #[test]
    fn only_first_five_core_tools_stay_eager() {
        let plan = plan_loading(&profile(100_000, 20, true), &tools(12, 1, true));
        assert_eq!(plan.eager, names(&["t0", "t1", "t2", "t3", "t4"]));
        assert_eq!(plan.deferred.len(), 7);
        assert_eq!(plan.deferred[0], "t5");
    }

    #[test]
    fn input_order_is_preserved() {
        let mut t = tools(12, 1, false);
        t[9].core = true;
        t[2].core = true;
        t[7].core = true;
        let plan = plan_loading(&profile(100_000, 20, false), &t);
        assert_eq!(plan.eager, names(&["t2", "t7", "t9"]));
        assert_eq!(
            plan.deferred,
            names(&["t0", "t1", "t3", "t4", "t5", "t6", "t8", "t10", "t11"])
        );
    }

    #[test]
    fn empty_tool_list_is_all_eager() {
        let plan = plan_loading(&profile(100_000, 0, false), &[]);
        assert!(plan.eager.is_empty());
        assert!(plan.deferred.is_empty());
        assert_eq!(plan.search, None);
    }
}
