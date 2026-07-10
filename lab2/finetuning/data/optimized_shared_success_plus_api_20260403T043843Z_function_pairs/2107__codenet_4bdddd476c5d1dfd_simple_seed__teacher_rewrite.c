/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2107
 * Dataset record id: teacher::codenet_4bdddd476c5d1dfd_simple_seed::grounded_direct_v1
 * sample_id: codenet_4bdddd476c5d1dfd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void solve(int a, int b, int *dpa, int *dpb) {
    int cols = b + 1;
    for (int i = 2; i < a + b; i++) {
        if (i <= ((a <= b) ? a : b)) {
            for (int j = 1; j < i; j++) {
                dpa[(i - j) * cols + j] += dpa[(i - j - 1) * cols + (j - 1)];
                dpb[(i - j) * cols + j] += dpb[(i - j - 1) * cols + (j - 1)];
            }
        } else if (a >= b && i <= a + 1) {
            int upper = (i - 1 < b) ? (i - 1) : b;
            for (int j = 1; j <= upper; j++) {
                dpa[(i - j) * cols + j] += dpa[(i - j - 1) * cols + (j - 1)];
                dpb[(i - j) * cols + j] += dpb[(i - j - 1) * cols + (j - 1)];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int a, int b, int *dpa, int *dpb)
{
    int cols = b + 1;
    int minab = (a <= b) ? a : b;

    int stride_elems = cols - 1;
    ptrdiff_t stride_bytes =
        (ptrdiff_t)stride_elems * (ptrdiff_t)sizeof(int32_t);
    ptrdiff_t back_offset = (ptrdiff_t)(cols + 1);

    for (int i = 2; i < a + b; i++) {
        int upper;
        if (i <= minab) {
            upper = i - 1;
        } else if (a >= b && i <= a + 1) {
            upper = (i - 1 < b) ? (i - 1) : b;
        } else {
            continue;
        }

        if (upper <= 0) {
            continue;
        }

        ptrdiff_t base_offset =
            (ptrdiff_t)(i - upper) * (ptrdiff_t)cols + (ptrdiff_t)upper;

        int32_t *pa = (int32_t *)dpa + base_offset;
        int32_t *pb = (int32_t *)dpb + base_offset;
        int32_t *sa = pa - back_offset;
        int32_t *sb = pb - back_offset;

        size_t remaining = (size_t)upper;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t vda = __riscv_vlse32_v_i32m1(pa, stride_bytes, vl);
            vint32m1_t vsa = __riscv_vlse32_v_i32m1(sa, stride_bytes, vl);
            vda = __riscv_vadd_vv_i32m1(vda, vsa, vl);
            __riscv_vsse32_v_i32m1(pa, stride_bytes, vda, vl);

            vint32m1_t vdb = __riscv_vlse32_v_i32m1(pb, stride_bytes, vl);
            vint32m1_t vsb = __riscv_vlse32_v_i32m1(sb, stride_bytes, vl);
            vdb = __riscv_vadd_vv_i32m1(vdb, vsb, vl);
            __riscv_vsse32_v_i32m1(pb, stride_bytes, vdb, vl);

            ptrdiff_t adv = (ptrdiff_t)vl * (ptrdiff_t)stride_elems;
            pa += adv;
            pb += adv;
            sa += adv;
            sb += adv;
            remaining -= vl;
        }
    }
}
