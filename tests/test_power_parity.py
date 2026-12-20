"""Reference parity tests verifying exact power calculations against G*Power 3.1 & R `pwr`."""

from __future__ import annotations

import math

import pytest

from dar.engine.design.models import (
    CalculationMode,
    EffectSizeConvertRequest,
    PowerRequest,
    TailType,
    TestFamily,
)
from dar.engine.design.power import convert_effect_size, run_power_analysis


class TestGPowerAndRParity:
    """Verified reference benchmarks from G*Power 3.1 and R's `pwr` package."""

    def test_independent_t_medium_two_tailed(self):
        # G*Power 3.1 / pwr.t.test(d=0.5, sig.level=0.05, power=0.80): n1=n2=64, N=128, power=0.80146
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.T_INDEPENDENT,
                mode=CalculationMode.A_PRIORI,
                alpha=0.05,
                tails=TailType.TWO_SIDED,
                effect_size=0.50,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.total_n == 128
        assert res.group_sizes == [64, 64]
        assert res.achieved_power == pytest.approx(0.80146, abs=1e-4)

    def test_independent_t_small_and_large(self):
        small = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.T_INDEPENDENT,
                effect_size=0.20,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        large = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.T_INDEPENDENT,
                effect_size=0.80,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert small.total_n == 788
        assert small.group_sizes == [394, 394]
        assert large.total_n == 52
        assert large.group_sizes == [26, 26]

    def test_independent_t_unequal_allocation(self):
        # G*Power 3.1: d=0.5, alpha=0.05, two-tailed, power=0.80, allocation n2/n1=2 -> n1=48, n2=96, N=144
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.T_INDEPENDENT,
                effect_size=0.50,
                target_power=0.80,
                allocation_ratio=2.0,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.group_sizes == [48, 96]
        assert res.total_n == 144
        assert res.achieved_power >= 0.80

    def test_paired_and_one_sample_t(self):
        # G*Power 3.1 / pwr.t.test(type="paired", d=0.5, power=0.80): N=34, power=0.80778
        for fam in (TestFamily.T_PAIRED, TestFamily.T_ONE_SAMPLE):
            res = run_power_analysis(
                PowerRequest(
                    test_family=fam,
                    effect_size=0.50,
                    target_power=0.80,
                    include_curve=False,
                    include_sensitivity_table=False,
                )
            )
            assert res.total_n == 34
            assert res.achieved_power == pytest.approx(0.80778, abs=1e-4)

    def test_one_way_anova_three_and_four_groups(self):
        # G*Power 3.1 / pwr.anova.test(k=3, f=0.25, sig.level=0.05, power=0.80): n=53/group, N=159, power=0.8049
        res3 = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_ONE_WAY,
                effect_size=0.25,
                target_power=0.80,
                num_groups=3,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res3.total_n == 159
        assert res3.group_sizes == [53, 53, 53]
        assert res3.achieved_power == pytest.approx(0.80489, abs=1e-4)

        # k=4, f=0.25, power=0.80: n=45/group, N=180
        res4 = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_ONE_WAY,
                effect_size=0.25,
                target_power=0.80,
                num_groups=4,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res4.total_n == 180
        assert res4.group_sizes == [45, 45, 45, 45]

    def test_rcbd_blocked_anova_power_and_relative_efficiency(self):
        # Blocking absorbing 40% of CRD error variance must require strictly fewer total units than unblocked CRD
        crd = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_ONE_WAY,
                effect_size=0.25,
                target_power=0.80,
                num_groups=3,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        rcbd = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_RCBD,
                effect_size=0.25,
                target_power=0.80,
                num_groups=3,
                corr_among_measures=0.40,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert rcbd.total_n < crd.total_n
        assert rcbd.total_n % 3 == 0
        assert rcbd.achieved_power >= 0.80
        assert rcbd.parameters_used["expected_relative_efficiency"] > 1.5
        assert any("Relative Efficiency" in note for note in rcbd.notes)

        # When rho_block = 0, blocking pays a small df penalty -> RE <= 1.0 and N_rcbd >= N_crd
        rcbd_zero = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_RCBD,
                effect_size=0.25,
                target_power=0.80,
                num_groups=3,
                corr_among_measures=0.0,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert rcbd_zero.total_n >= crd.total_n
        assert rcbd_zero.parameters_used["expected_relative_efficiency"] <= 1.0

    def test_factorial_anova_2x2_interaction(self):
        # G*Power 3.1: Fixed effects special, f=0.25, alpha=0.05, power=0.80, df1=1, k=4 -> N=128
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_FACTORIAL,
                effect_size=0.25,
                target_power=0.80,
                numerator_df=1,
                num_groups=4,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.total_n == 128
        assert res.achieved_power >= 0.80

    def test_rm_anova_within_factors(self):
        # G*Power 3.1 default: g=1, m=4, f=0.25, rho=0.5, eps=1.0, alpha=0.05, power=0.80 -> N=24
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_RM_WITHIN,
                effect_size=0.25,
                target_power=0.80,
                num_groups=1,
                num_measurements=4,
                corr_among_measures=0.50,
                nonsphericity_eps=1.0,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.total_n == 24
        assert res.achieved_power >= 0.80

        # Lower nonsphericity epsilon=0.75 should require a larger sample size
        res_eps = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.ANOVA_RM_WITHIN,
                effect_size=0.25,
                target_power=0.80,
                num_groups=1,
                num_measurements=4,
                corr_among_measures=0.50,
                nonsphericity_eps=0.75,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res_eps.total_n > res.total_n

    def test_pearson_correlation(self):
        # R pwr.r.test(r=0.30, sig.level=0.05, power=0.80): n=84.07 -> N=85 (G*Power exact=84)
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.CORRELATION_PEARSON,
                effect_size=0.30,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.total_n in (84, 85)
        assert res.achieved_power >= 0.80

    def test_spearman_rank_correlation(self):
        # Bonett & Wright (2000) / Pitman ARE (~95.5% vs Pearson): rho_s=0.30, two-tailed, 0.80 -> N=89-90
        pearson = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.CORRELATION_PEARSON,
                effect_size=0.30,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        spearman = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.CORRELATION_SPEARMAN,
                effect_size=0.30,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert spearman.total_n in (89, 90)
        assert spearman.total_n > pearson.total_n
        assert spearman.achieved_power >= 0.80

        # One-tailed should require fewer participants than two-tailed
        one_tailed = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.CORRELATION_SPEARMAN,
                tails=TailType.ONE_SIDED,
                effect_size=0.30,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert one_tailed.total_n < spearman.total_n
        assert one_tailed.achieved_power >= 0.80

    def test_multiple_linear_regression(self):
        # G*Power 3.1: R^2 deviation from zero, f^2=0.15, alpha=0.05, power=0.80, p=3 -> N=77
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.REGRESSION_LINEAR,
                effect_size=0.15,
                target_power=0.80,
                num_predictors=3,
                tested_predictors=3,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.total_n == 77
        assert res.achieved_power == pytest.approx(0.80176, abs=1e-4)

        # Incremental R^2 increase: p=5, u=2, f^2=0.15 -> N=68
        res_inc = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.REGRESSION_LINEAR,
                effect_size=0.15,
                target_power=0.80,
                num_predictors=5,
                tested_predictors=2,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res_inc.total_n == 68
        assert res_inc.achieved_power >= 0.80

    def test_two_proportions(self):
        # R pwr.2p.test(h=ES.h(0.5, 0.3), power=0.80): n=92.7 -> 93/group, N=186
        h = 2 * math.asin(math.sqrt(0.5)) - 2 * math.asin(math.sqrt(0.3))
        res = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.PROPORTIONS_TWO,
                effect_size=h,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res.group_sizes == [93, 93]
        assert res.total_n == 186

    def test_chi_square(self):
        # G*Power 3.1 / pwr.chisq.test(w=0.30, df=1, power=0.80): N=88; df=4: N=133
        res1 = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.CHI_SQUARE,
                effect_size=0.30,
                numerator_df=1,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        res4 = run_power_analysis(
            PowerRequest(
                test_family=TestFamily.CHI_SQUARE,
                effect_size=0.30,
                numerator_df=4,
                target_power=0.80,
                include_curve=False,
                include_sensitivity_table=False,
            )
        )
        assert res1.total_n == 88
        assert res4.total_n == 133


@pytest.mark.parametrize(
    "family,es",
    [
        (TestFamily.T_INDEPENDENT, 0.50),
        (TestFamily.T_PAIRED, 0.40),
        (TestFamily.T_ONE_SAMPLE, 0.45),
        (TestFamily.ANOVA_ONE_WAY, 0.25),
        (TestFamily.ANOVA_RCBD, 0.25),
        (TestFamily.ANOVA_FACTORIAL, 0.25),
        (TestFamily.ANOVA_RM_WITHIN, 0.25),
        (TestFamily.CORRELATION_PEARSON, 0.30),
        (TestFamily.CORRELATION_SPEARMAN, 0.30),
        (TestFamily.REGRESSION_LINEAR, 0.15),
        (TestFamily.PROPORTIONS_TWO, 0.40),
        (TestFamily.CHI_SQUARE, 0.30),
    ],
)
def test_roundtrip_consistency_across_all_modes(family: TestFamily, es: float):
    """Verify a_priori -> post_hoc -> sensitivity round-trip recovers exact power and effect size."""
    ap = run_power_analysis(
        PowerRequest(
            test_family=family,
            mode=CalculationMode.A_PRIORI,
            effect_size=es,
            target_power=0.80,
            include_curve=False,
            include_sensitivity_table=False,
        )
    )
    ph = run_power_analysis(
        PowerRequest(
            test_family=family,
            mode=CalculationMode.POST_HOC,
            effect_size=es,
            total_n=ap.total_n,
            include_curve=False,
            include_sensitivity_table=False,
        )
    )
    assert ph.achieved_power == pytest.approx(ap.achieved_power, abs=1e-5)

    sens = run_power_analysis(
        PowerRequest(
            test_family=family,
            mode=CalculationMode.SENSITIVITY,
            total_n=ap.total_n,
            target_power=ap.achieved_power,
            include_curve=False,
            include_sensitivity_table=False,
        )
    )
    assert sens.effect_size == pytest.approx(es, abs=1e-4)


def test_attrition_recruitment_inflation():
    res = run_power_analysis(
        PowerRequest(
            test_family=TestFamily.T_INDEPENDENT,
            effect_size=0.50,
            target_power=0.80,
            attrition_rate=0.20,
            include_curve=False,
            include_sensitivity_table=False,
        )
    )
    assert res.total_n == 128
    assert res.group_sizes == [64, 64]
    assert res.recruitment_group_sizes == [80, 80]
    assert res.recruitment_total_n == 160


def test_effect_size_converters():
    d = convert_effect_size(
        EffectSizeConvertRequest(conversion="means_independent", mean1=10, mean2=8.5, sd1=3, sd2=3)
    )
    assert d.value == pytest.approx(0.5, abs=1e-4)

    dz = convert_effect_size(
        EffectSizeConvertRequest(conversion="means_paired", mean1=10, mean2=11.5, sd1=3, sd2=3, corr=0.5)
    )
    assert dz.value == pytest.approx(0.5, abs=1e-4)

    f = convert_effect_size(EffectSizeConvertRequest(conversion="eta_sq_to_f", eta_sq=0.06))
    assert f.value == pytest.approx(math.sqrt(0.06 / 0.94), abs=1e-4)

    f2 = convert_effect_size(EffectSizeConvertRequest(conversion="r_sq_to_f_sq", r_sq=0.20))
    assert f2.value == pytest.approx(0.25, abs=1e-4)

    h = convert_effect_size(EffectSizeConvertRequest(conversion="proportions_to_h", p1=0.5, p2=0.3))
    assert h.value == pytest.approx(0.4115, abs=1e-3)

    w = convert_effect_size(
        EffectSizeConvertRequest(conversion="cramers_v_to_w", cramers_v=0.3, rows=2, cols=3)
    )
    assert w.value == pytest.approx(0.3, abs=1e-4)
    assert w.extra["df"] == 2


@pytest.mark.parametrize(
    "family,es",
    [
        (TestFamily.T_INDEPENDENT, 0.20),
        (TestFamily.T_PAIRED, 0.20),
        (TestFamily.T_ONE_SAMPLE, 0.20),
        (TestFamily.ANOVA_ONE_WAY, 0.10),
        (TestFamily.ANOVA_RCBD, 0.10),
        (TestFamily.ANOVA_FACTORIAL, 0.10),
        (TestFamily.ANOVA_RM_WITHIN, 0.10),
        (TestFamily.CORRELATION_PEARSON, 0.10),
        (TestFamily.CORRELATION_SPEARMAN, 0.10),
        (TestFamily.REGRESSION_LINEAR, 0.02),
        (TestFamily.PROPORTIONS_TWO, 0.20),
        (TestFamily.CHI_SQUARE, 0.10),
    ],
)
def test_power_curves_are_finite_and_monotone_for_small_effects(family: TestFamily, es: float):
    """Regression test: large-N benchmark curves (e.g. d=0.8 at N=1400) must never drop or NaN."""
    res = run_power_analysis(
        PowerRequest(
            test_family=family,
            mode=CalculationMode.A_PRIORI,
            effect_size=es,
            target_power=0.80,
            include_curve=True,
            include_sensitivity_table=False,
        )
    )
    assert len(res.curves) >= 3
    for series in res.curves:
        assert len(series.points) >= 10
        powers = [pt.power for pt in series.points]
        for prev, curr in zip(powers, powers[1:]):
            assert math.isfinite(curr)
            assert 0.0 <= curr <= 1.0
            assert curr >= prev - 1e-4, f"Non-monotone curve {series.label} in {family}: {prev} -> {curr}"

