/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5228
 * Dataset record id: teacher::codenet_cef86ceae332f8d3_variant_a::grounded_direct_v1
 * sample_id: codenet_cef86ceae332f8d3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int relax_offset_costs(const int *jump, const int *weight, int n, int max_rounds, int unreachable, int *cost, int *unstable_edges) {
    int total_updates = 0;

    for (int round = 0; round < max_rounds; ++round) {
        int updates_this_round = 0;
        for (int i = 0; i < n; ++i) {
            int to = i + jump[i];
            if (to < 0 || to >= n || cost[i] == unreachable) {
                continue;
            }

            long long candidate = (long long)cost[i] + (long long)weight[i];
            if (candidate < (long long)cost[to]) {
                if (candidate < -2147483648LL) candidate = -2147483648LL;
                if (candidate > 2147483647LL) candidate = 2147483647LL;
                cost[to] = (int)candidate;
                ++updates_this_round;
            }
        }

        total_updates += updates_this_round;
        if (updates_this_round == 0) {
            break;
        }
    }

    int violations = 0;
    for (int i = 0; i < n; ++i) {
        int to = i + jump[i];
        if (to < 0 || to >= n || cost[i] == unreachable) {
            continue;
        }

        long long candidate = (long long)cost[i] + (long long)weight[i];
        if (candidate < (long long)cost[to]) {
            ++violations;
        }
    }

    if (unstable_edges != 0) {
        *unstable_edges = violations;
    }

    return total_updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_offset_costs(const int *jump, const int *weight, int n, int max_rounds, int unreachable, int *cost, int *unstable_edges)
{
    int total_updates = 0;

    for (int round = 0; round < max_rounds; ++round) {
        int updates_this_round = 0;
        for (int i = 0; i < n; ++i) {
            const int to = i + jump[i];
            if ((unsigned)to >= (unsigned)n) {
                continue;
            }

            const int ci = cost[i];
            if (ci == unreachable) {
                continue;
            }

            long long candidate = (long long)ci + (long long)weight[i];
            if (candidate < (long long)cost[to]) {
                if (candidate < (-2147483647LL - 1LL)) candidate = (-2147483647LL - 1LL);
                if (candidate > 2147483647LL) candidate = 2147483647LL;
                cost[to] = (int)candidate;
                ++updates_this_round;
            }
        }

        total_updates += updates_this_round;
        if (updates_this_round == 0) {
            break;
        }
    }

    int violations = 0;
    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vlmax);

        for (int base = 0; base < n; base += (int)vlmax) {
            const unsigned remaining = (unsigned)(n - base);
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const vint32m1_t vjump = __riscv_vle32_v_i32m1_m(m_active, jump + base, vlmax);
            const vint32m1_t vweight = __riscv_vle32_v_i32m1_m(m_active, weight + base, vlmax);
            const vint32m1_t vcost_i = __riscv_vle32_v_i32m1_m(m_active, cost + base, vlmax);

            const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);
            const vint32m1_t vi = __riscv_vadd_vx_i32m1(vid_i, base, vlmax);
            const vint32m1_t vto = __riscv_vadd_vv_i32m1(vi, vjump, vlmax);
            const vuint32m1_t vto_u = __riscv_vreinterpret_v_i32m1_u32m1(vto);

            vbool32_t m_valid = m_active;
            m_valid = __riscv_vmand_mm_b32(
                m_valid, __riscv_vmsltu_vx_u32m1_b32(vto_u, (unsigned)n, vlmax), vlmax);
            m_valid = __riscv_vmand_mm_b32(
                m_valid, __riscv_vmsne_vx_i32m1_b32(vcost_i, unreachable, vlmax), vlmax);

            const vint64m2_t vcand = __riscv_vwadd_vv_i64m2(vcost_i, vweight, vlmax);

            const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vto_u, 2, vlmax);
            const vint32m1_t vcost_to =
                __riscv_vloxei32_v_i32m1_m(m_valid, (const int32_t *)cost, voff, vlmax);
            const vint64m2_t vcost_to_64 = __riscv_vwadd_vx_i64m2(vcost_to, 0, vlmax);

            const vbool32_t m_violate = __riscv_vmslt_vv_i64m2_b32(vcand, vcost_to_64, vlmax);
            const vbool32_t m_update = __riscv_vmand_mm_b32(m_valid, m_violate, vlmax);
            vcnt = __riscv_vadd_vx_u32m1_m(m_update, vcnt, 1, vlmax);
        }

        const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
        const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero_u32, vlmax);
        uint32_t sum0;
        __riscv_vse32_v_u32m1(&sum0, vsum, 1);
        violations = (int)sum0;
    }

    if (unstable_edges != 0) {
        *unstable_edges = violations;
    }

    return total_updates;
}
