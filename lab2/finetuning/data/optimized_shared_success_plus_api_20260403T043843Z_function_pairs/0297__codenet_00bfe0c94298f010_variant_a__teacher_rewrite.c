/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0297
 * Dataset record id: teacher::codenet_00bfe0c94298f010_variant_a::grounded_direct_v1
 * sample_id: codenet_00bfe0c94298f010_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int build_ancestor_jump_table(const int *parent, int n, int levels, int *up, int *active_per_level) {
    if (!parent || !up || n <= 0 || levels <= 0) {
        return 0;
    }

    long long checksum = 0;
    int active = 0;

    for (int v = 0; v < n; ++v) {
        int p = parent[v];
        if (p >= 0 && p < n) {
            up[v] = p;
            ++active;
            checksum += (long long)(v + 1) * (p + 1);
        } else {
            up[v] = -1;
        }
    }
    if (active_per_level) {
        active_per_level[0] = active;
    }

    for (int level = 1; level < levels; ++level) {
        int prev_off = (level - 1) * n;
        int cur_off = level * n;
        active = 0;

        for (int v = 0; v < n; ++v) {
            int mid = up[prev_off + v];
            int anc = -1;

            if (mid >= 0 && mid < n) {
                anc = up[prev_off + mid];
                if (anc >= 0) {
                    ++active;
                    if (((v + level) & 1) != 0) {
                        checksum += anc + 1;
                    }
                }
            }

            up[cur_off + v] = anc;
        }

        if (active_per_level) {
            active_per_level[level] = active;
        }

        if (active == 0) {
            for (int rest = level + 1; rest < levels; ++rest) {
                int off = rest * n;
                for (int v = 0; v < n; ++v) {
                    up[off + v] = -1;
                }
                if (active_per_level) {
                    active_per_level[rest] = 0;
                }
            }
            break;
        }
    }

    return (int)(checksum % 2147483647LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_ancestor_jump_table(const int *parent, int n, int levels, int *up, int *active_per_level)
{
    if (!parent || !up || n <= 0 || levels <= 0) {
        return 0;
    }

    long long checksum = 0;
    int active = 0;

    for (int v = 0; v < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
        vuint32m1_t vp = __riscv_vle32_v_u32m1((const uint32_t *)(parent + v), vl);
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vp, (uint32_t)n, vl);
        vbool32_t m_invalid = __riscv_vmnot_m_b32(m_valid, vl);

        vuint32m1_t vout = __riscv_vmerge_vxm_u32m1(vp, 0xFFFFFFFFu, m_invalid, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(up + v), vout, vl);

        active += (int)__riscv_vcpop_m_b32(m_valid, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx1 = __riscv_vadd_vx_u32m1(vid, (uint32_t)(v + 1), vl);
        vuint32m1_t vp1 = __riscv_vadd_vx_u32m1(vp, 1u, vl);
        vuint64m2_t vprod = __riscv_vwmulu_vv_u64m2(vidx1, vp1, vl);
        vprod = __riscv_vmerge_vxm_u64m2(vprod, 0ULL, m_invalid, vl);
        vuint64m1_t vsum = __riscv_vmv_v_x_u64m1(0ULL, 1);
        vsum = __riscv_vredsum_vs_u64m2_u64m1(vprod, vsum, vl);
        checksum += (long long)__riscv_vmv_x_s_u64m1_u64(vsum);

        v += (int)vl;
    }

    if (active_per_level) {
        active_per_level[0] = active;
    }

    for (int level = 1; level < levels; ++level) {
        int prev_off = (level - 1) * n;
        int cur_off = level * n;
        active = 0;

        for (int v = 0; v < n; ++v) {
            int mid = up[prev_off + v];
            int anc = -1;

            if (mid >= 0 && mid < n) {
                anc = up[prev_off + mid];
                if (anc >= 0) {
                    ++active;
                    if (((v + level) & 1) != 0) {
                        checksum += (long long)(anc + 1);
                    }
                }
            }

            up[cur_off + v] = anc;
        }

        if (active_per_level) {
            active_per_level[level] = active;
        }

        if (active == 0) {
            for (int rest = level + 1; rest < levels; ++rest) {
                int off = rest * n;
                for (int v = 0; v < n; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
                    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(up + off + v), vneg1, vl);
                    v += (int)vl;
                }
                if (active_per_level) {
                    active_per_level[rest] = 0;
                }
            }
            break;
        }
    }

    return (int)(checksum % 2147483647LL);
}
