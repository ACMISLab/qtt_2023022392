/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3876
 * Dataset record id: teacher::codenet_945a2463d48f3f4c_variant_a::grounded_direct_v1
 * sample_id: codenet_945a2463d48f3f4c_variant_a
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
int propagate_plateau_1d(const int *arr, int n, int stride, int target, int *mark, int max_passes)
{
    if (arr == 0 || mark == 0 || n <= 0 || max_passes <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int updates = 0;
    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;
        for (int i = 0; i < n; ++i) {
            if (mark[i] != 0) {
                continue;
            }

            const int *cur = arr + i;
            if (*cur != target) {
                continue;
            }

            int left = i - stride;
            int right = i + stride;
            int linked = 0;

            if (left >= 0 && mark[left] != 0) {
                linked = 1;
            }
            if (right < n && mark[right] != 0) {
                linked = 1;
            }

            if (linked) {
                mark[i] = 1;
                ++updates;
                changed = 1;
            }
        }
        if (!changed) {
            break;
        }
    }

    int reduction = 0;
    for (int i = 0; i < n; i += stride) {
        if (mark[i] != 0) {
            reduction += arr[i];
        } else if (arr[i] > target) {
            reduction -= (arr[i] - target);
        }
    }

    return reduction + updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_plateau_1d(const int *arr, int n, int stride, int target, int *mark, int max_passes)
{
    if (arr == 0 || mark == 0 || n <= 0 || max_passes <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int updates = 0;

    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;
        for (int i = 0; i < n; ++i) {
            if (mark[i] != 0) {
                continue;
            }
            if (arr[i] != target) {
                continue;
            }

            int linked = 0;
            int left = i - stride;
            if (left >= 0 && mark[left] != 0) {
                linked = 1;
            }
            int right = i + stride;
            if (right < n && mark[right] != 0) {
                linked = 1;
            }

            if (linked) {
                mark[i] = 1;
                ++updates;
                changed = 1;
            }
        }
        if (!changed) {
            break;
        }
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        vint32m1_t varr = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vmark = __riscv_vlse32_v_i32m1(mark + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_mark = __riscv_vmsne_vx_i32m1_b32(vmark, 0, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(varr, target, vl);
        vbool32_t m_unmarked = __riscv_vmnot_m_b32(m_mark, vl);
        vbool32_t m_gt_unmarked = __riscv_vmand_mm_b32(m_gt, m_unmarked, vl);

        vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl);
        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);

        vcontrib = __riscv_vadd_vv_i32m1_m(m_mark, vcontrib, varr, vl);

        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vtarget, varr, vl);
        vcontrib = __riscv_vadd_vv_i32m1_m(m_gt_unmarked, vcontrib, vneg, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
        k += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int reduction = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    return reduction + updates;
}
