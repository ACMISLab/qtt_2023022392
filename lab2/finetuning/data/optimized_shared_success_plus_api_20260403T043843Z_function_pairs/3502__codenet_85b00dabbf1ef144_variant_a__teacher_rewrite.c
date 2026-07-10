/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3502
 * Dataset record id: teacher::codenet_85b00dabbf1ef144_variant_a::grounded_direct_v1
 * sample_id: codenet_85b00dabbf1ef144_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int suppress_strided_outliers(const int *samples, int n, int *active, long long *weighted_sum) {
    if (samples == 0 || active == 0 || weighted_sum == 0 || n <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }
    active[0] = 0;

    for (int pivot = 2; pivot < n; ++pivot) {
        if (!active[pivot]) {
            continue;
        }

        int base = samples[pivot];
        int tolerance = (pivot % 5) + 1;
        for (int j = pivot + pivot; j < n; j += pivot) {
            int diff = samples[j] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= tolerance || samples[j] == samples[j - pivot]) {
                active[j] = 0;
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            acc += (long long)samples[i] * (i + 1);
            ++kept;
        } else {
            int v = samples[i];
            if (v < 0) {
                v = -v;
            }
            acc -= v;
        }
    }

    *weighted_sum = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_strided_outliers(const int *samples, int n, int *active, long long *weighted_sum)
{
    if (samples == 0 || active == 0 || weighted_sum == 0 || n <= 0) {
        return -1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(active + i, ones, vl);
        i += (int)vl;
    }
    active[0] = 0;

    for (int pivot = 2; pivot < n; ++pivot) {
        if (!active[pivot]) {
            continue;
        }

        int base = samples[pivot];
        int tolerance = (pivot % 5) + 1;
        for (int j = pivot + pivot; j < n; j += pivot) {
            int diff = samples[j] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= tolerance || samples[j] == samples[j - pivot]) {
                active[j] = 0;
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    {
        size_t vl = __riscv_vsetvl_e64m1((size_t)n);
        const int step = (int)vl;

        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vkept = __riscv_vmv_v_x_i64m1(0, vl);
        vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);

        int k = 0;
        for (; k + step <= n; k += step) {
            vint32mf2_t vs = __riscv_vle32_v_i32mf2((const int32_t *)(samples + k), vl);
            vint32mf2_t va = __riscv_vle32_v_i32mf2((const int32_t *)(active + k), vl);
            vbool64_t m_keep = __riscv_vmsne_vx_i32mf2_b64(va, 0, vl);

            vuint32mf2_t vidx_u = __riscv_vadd_vx_u32mf2(vid, (uint32_t)(k + 1), vl);
            vint32mf2_t vidx = __riscv_vreinterpret_v_u32mf2_i32mf2(vidx_u);
            vint64m1_t vmul = __riscv_vwmul_vv_i64m1(vs, vidx, vl);

            vint32mf2_t vsign = __riscv_vsra_vx_i32mf2(vs, 31, vl);
            vint32mf2_t vtmp = __riscv_vxor_vv_i32mf2(vs, vsign, vl);
            vint32mf2_t vabs = __riscv_vsub_vv_i32mf2(vtmp, vsign, vl);
            vint64m1_t vabs64 = __riscv_vwadd_vx_i64m1(vabs, 0, vl);
            vint64m1_t vnegabs = __riscv_vneg_v_i64m1(vabs64, vl);

            vacc = __riscv_vadd_vv_i64m1(vacc, vnegabs, vl);
            vint64m1_t vdelta = __riscv_vsub_vv_i64m1(vmul, vnegabs, vl);
            vacc = __riscv_vadd_vv_i64m1_m(m_keep, vacc, vdelta, vl);

            vkept = __riscv_vadd_vx_i64m1_m(m_keep, vkept, 1, vl);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vred_acc = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl);
        vint64m1_t vred_kept = __riscv_vredsum_vs_i64m1_i64m1(vkept, vzero, vl);

        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred_acc, 1);
        acc = (long long)tmp[0];
        __riscv_vse64_v_i64m1(tmp, vred_kept, 1);
        kept = (int)tmp[0];

        for (; k < n; ++k) {
            if (active[k]) {
                acc += (long long)samples[k] * (k + 1);
                ++kept;
            } else {
                int v = samples[k];
                if (v < 0) {
                    v = -v;
                }
                acc -= v;
            }
        }
    }

    *weighted_sum = acc;
    return kept;
}
