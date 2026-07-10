/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3339
 * Dataset record id: teacher::codenet_7efcbfc1c353021d_variant_a::grounded_direct_v1
 * sample_id: codenet_7efcbfc1c353021d_variant_a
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
int stride_bucket_reduce(int *bucket, const int *samples, int n, int threshold) {
    int total = 0;
    for (int i = 1; i < n; ++i) {
        if (bucket[i] <= threshold) {
            int step = i + 1;
            int pivot = samples[i];
            for (int j = i + step; j < n; j += step) {
                if (samples[j] >= pivot) {
                    bucket[j] += 2;
                } else {
                    bucket[j] -= 1;
                }
                total += bucket[j];
            }
        } else {
            total += bucket[i];
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_bucket_reduce(int *bucket, const int *samples, int n, int threshold)
{
    int total = 0;
    for (int i = 1; i < n; ++i) {
        int bi = bucket[i];
        if (bi <= threshold) {
            int step = i + 1;
            int pivot = samples[i];

            int j0 = i + step;
            if (j0 >= n) {
                continue;
            }

            int count = (n - j0 + step - 1) / step;
            if (count <= 0) {
                continue;
            }

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

            int processed = 0;
            while (processed < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

                int32_t *bptr = (int32_t *)(bucket + (j0 + processed * step));
                const int32_t *sptr = (const int32_t *)(samples + (j0 + processed * step));

                vint32m1_t vb = __riscv_vlse32_v_i32m1(bptr, stride_bytes, vl);
                vint32m1_t vs = __riscv_vlse32_v_i32m1(sptr, stride_bytes, vl);

                vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vs, pivot, vl);
                vint32m1_t vdelta = __riscv_vmv_v_x_i32m1(-1, vl);
                vdelta = __riscv_vadd_vx_i32m1_m(ge, vdelta, 3, vl);

                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vb, vdelta, vl);
                __riscv_vsse32_v_i32m1(bptr, stride_bytes, vnew, vl);

                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vnew, vl);

                processed += (int)vl;
            }

            total += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax));
        } else {
            total += bi;
        }
    }
    return total;
}
