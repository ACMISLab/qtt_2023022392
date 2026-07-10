/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4073
 * Dataset record id: teacher::codenet_9d0ad8a3d4d428af_variant_a::grounded_direct_v1
 * sample_id: codenet_9d0ad8a3d4d428af_variant_a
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
int count_quadruples_strided(const int *a, int n, int target, int stride, int *lane_prefix, int lane_count) {
    if (a == 0 || lane_prefix == 0 || n <= 0 || stride <= 0 || lane_count <= 0) {
        return 0;
    }

    for (int t = 0; t < lane_count; ++t) {
        lane_prefix[t] = 0;
    }

    int total = 0;
    int lane = 0;

    for (int i = 0; i < n && lane < lane_count; i += stride, ++lane) {
        int local = 0;
        const int *pi = a + i;

        for (int j = i + stride; j < n; j += stride) {
            const int *pj = a + j;

            for (int k = j + stride; k < n; k += stride) {
                int partial = *pi + *pj + a[k];

                for (int l = k + stride; l < n; l += stride) {
                    if (partial + a[l] == target) {
                        ++local;
                    }
                }
            }
        }

        total += local;
        if (lane == 0) {
            lane_prefix[lane] = local;
        } else if (local >= lane_prefix[lane - 1]) {
            lane_prefix[lane] = local;
        } else {
            lane_prefix[lane] = lane_prefix[lane - 1];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_quadruples_strided(const int *a, int n, int target, int stride, int *lane_prefix, int lane_count)
{
    if (a == 0 || lane_prefix == 0 || n <= 0 || stride <= 0 || lane_count <= 0) {
        return 0;
    }

    for (int t = 0; t < lane_count; ++t) {
        lane_prefix[t] = 0;
    }

    int total = 0;
    int lane = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n && lane < lane_count; i += stride, ++lane) {
        int local = 0;
        int ai = a[i];

        for (int j = i + stride; j < n; j += stride) {
            int aj = a[j];

            for (int k = j + stride; k < n; k += stride) {
                int partial = ai + aj + a[k];
                int l0 = k + stride;

                if (l0 < n) {
                    int count = ((n - 1 - l0) / stride) + 1;
                    int idx = 0;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);
                    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);

                    while (idx < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                        vint32m1_t vlvals = __riscv_vlse32_v_i32m1(a + l0 + idx * stride, byte_stride, vl);
                        vint32m1_t vsums = __riscv_vadd_vx_i32m1(vlvals, partial, vl);
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsums, target, vl);
                        vuint32m1_t vhit = __riscv_vmerge_vxm_u32m1(vzero, 1u, meq, vl);
                        vcnt = __riscv_vadd_vv_u32m1(vcnt, vhit, vl);

                        idx += (int)vl;
                    }

                    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
                    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlred);
                    uint32_t hits = 0;
                    size_t one = __riscv_vsetvl_e32m1(1);
                    __riscv_vse32_v_u32m1(&hits, vred, one);
                    local += (int)hits;
                }
            }
        }

        total += local;
        if (lane == 0) {
            lane_prefix[lane] = local;
        } else if (local >= lane_prefix[lane - 1]) {
            lane_prefix[lane] = local;
        } else {
            lane_prefix[lane] = lane_prefix[lane - 1];
        }
    }

    return total;
}
