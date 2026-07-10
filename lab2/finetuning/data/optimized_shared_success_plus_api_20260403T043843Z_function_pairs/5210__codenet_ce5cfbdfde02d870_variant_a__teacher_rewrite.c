/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5210
 * Dataset record id: teacher::codenet_ce5cfbdfde02d870_variant_a::grounded_direct_v1
 * sample_id: codenet_ce5cfbdfde02d870_variant_a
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
int prune_and_reduce_by_stride(const int *values, int n, int *selected, long long *sum_out) {
    int i, j;
    long long sum = 0;
    int kept = 0;

    if (sum_out) {
        *sum_out = 0;
    }
    if (!values || !selected || n <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        selected[i] = (values[i] > 0) ? 1 : 0;
    }

    for (i = 0; i < n; ++i) {
        if (selected[i]) {
            int stride = values[i] % 7;
            int pivot = values[i];
            if (stride < 0) {
                stride = -stride;
            }
            stride += 1;

            for (j = i + stride; j < n; j += stride) {
                if (selected[j] && values[j] <= pivot) {
                    selected[j] = 0;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (selected[i]) {
            sum += (long long)values[i] * (long long)(i + 1);
            ++kept;
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_reduce_by_stride(const int *values, int n, int *selected, long long *sum_out)
{
    int i, j;
    long long sum = 0;
    int kept = 0;

    if (sum_out) {
        *sum_out = 0;
    }
    if (!values || !selected || n <= 0) {
        return 0;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vvals, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(vzero, (int32_t)1, m_pos, vl);
        __riscv_vse32_v_i32m1((int32_t *)(selected + i), vsel, vl);
        i += (int)vl;
    }

    for (i = 0; i < n; ++i) {
        if (selected[i]) {
            int stride = values[i] % 7;
            int pivot = values[i];
            if (stride < 0) {
                stride = -stride;
            }
            stride += 1;

            int start = i + stride;
            for (j = start; j < n; j += stride) {
                if (selected[j] && values[j] <= pivot) {
                    selected[j] = 0;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vsel = __riscv_vle32_v_i32m1((const int32_t *)(selected + i), vl);
        vbool32_t m_sel = __riscv_vmsne_vx_i32m1_b32(vsel, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmask = __riscv_vmerge_vxm_i32m1(vzero, (int32_t)1, m_sel, vl);

        vcnt_acc = __riscv_vadd_vv_i32m1(vcnt_acc, vmask, vl);

        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vvals = __riscv_vmul_vv_i32m1(vvals, vmask, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);
        vsum_acc = __riscv_vwmacc_vv_i64m2(vsum_acc, vvals, idx, vl);

        i += (int)vl;
    }

    {
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum_v = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero, vlmax);
        int64_t sum_scalar = 0;
        __riscv_vse64_v_i64m1(&sum_scalar, vsum_v, 1);
        sum = (long long)sum_scalar;
    }

    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vkept_v = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax);
        int32_t kept_scalar = 0;
        __riscv_vse32_v_i32m1(&kept_scalar, vkept_v, 1);
        kept = (int)kept_scalar;
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return kept;
}
