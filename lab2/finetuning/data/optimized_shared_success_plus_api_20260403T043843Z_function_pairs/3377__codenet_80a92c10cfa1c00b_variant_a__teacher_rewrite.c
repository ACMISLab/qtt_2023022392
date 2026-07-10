/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3377
 * Dataset record id: teacher::codenet_80a92c10cfa1c00b_variant_a::grounded_direct_v1
 * sample_id: codenet_80a92c10cfa1c00b_variant_a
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
int count_strided_quadruples(const int *data, int n, int stride, int target)
{
    int pair_hist[129];
    int i, j;
    int total = 0;
    int left_end;

    if (data == 0 || n < 4 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < 129; ++i) {
        pair_hist[i] = 0;
    }

    left_end = n / 2;
    for (i = 0; i < left_end; i += stride) {
        const int *pi = data + i;
        for (j = i + stride; j < left_end; j += stride) {
            int sum = *pi + *(data + j);
            if (sum >= 0 && sum < 129) {
                pair_hist[sum] += 1;
            }
        }
    }

    for (i = left_end; i < n; i += stride) {
        const int *pi = data + i;
        for (j = i + stride; j < n; j += stride) {
            int need = target - (*pi + *(data + j));
            if (need >= 0 && need < 129) {
                total += pair_hist[need];
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruples(const int *data, int n, int stride, int target)
{
    int pair_hist[129];

    if (data == 0 || n < 4 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < 129; ++i) {
        pair_hist[i] = 0;
    }

    int total = 0;
    const int left_end = n / 2;

    for (int i = 0; i < left_end; i += stride) {
        const int pi = data[i];
        for (int j = i + stride; j < left_end; j += stride) {
            const int sum = pi + data[j];
            if ((unsigned)sum < 129u) {
                pair_hist[sum] += 1;
            }
        }
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = left_end; i < n; i += stride) {
        const int pi = data[i];
        const int base_j = i + stride;
        const int remain = n - base_j;
        if (remain <= 0) {
            continue;
        }

        const int pair_count = (remain + stride - 1) / stride;
        int processed = 0;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)pair_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (processed < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - processed));
            const int32_t *pj = (const int32_t *)(data + base_j + processed * stride);

            vint32m1_t vj = __riscv_vlse32_v_i32m1(pj, byte_stride, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vj, pi, vl);
            vint32m1_t vt = __riscv_vmv_v_x_i32m1(target, vl);
            vint32m1_t vneed = __riscv_vsub_vv_i32m1(vt, vsum, vl);

            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vneed, 0, vl);
            vbool32_t m_lt129 = __riscv_vmslt_vx_i32m1_b32(vneed, 129, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lt129, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneed_c = __riscv_vmerge_vvm_i32m1(vzero, vneed, m_valid, vl);

            vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vneed_c);
            vidx = __riscv_vsll_vx_u32m1(vidx, 2, vl);

            vint32m1_t vhist = __riscv_vloxei32_v_i32m1((const int32_t *)pair_hist, vidx, vl);
            vhist = __riscv_vmerge_vvm_i32m1(vzero, vhist, m_valid, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vhist, vl);
            processed += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        total += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total;
}
