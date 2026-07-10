/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0432
 * Dataset record id: teacher::codenet_09ed0322e9996d62_variant_a::grounded_direct_v1
 * sample_id: codenet_09ed0322e9996d62_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_strided_min_with_floor(const int *x, int n, int stride, int floor_value, int *picked_count) {
    if (picked_count) {
        *picked_count = 0;
    }
    if (x == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int min_any = x[0];
    int min_filtered = 0;
    int has_filtered = 0;
    int count = 0;

    for (int i = 0, idx = 0; i < n; ++i, idx += stride) {
        int v = x[idx];

        if (v < min_any) {
            min_any = v;
        }

        if (v >= floor_value) {
            if (!has_filtered || v < min_filtered) {
                min_filtered = v;
                has_filtered = 1;
            }
            ++count;
        }
    }

    if (picked_count) {
        *picked_count = count;
    }
    return has_filtered ? min_filtered : min_any;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_min_with_floor(const int *x, int n, int stride, int floor_value, int *picked_count)
{
    if (picked_count) {
        *picked_count = 0;
    }
    if (x == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int min_any = 2147483647;
    int min_filtered = 2147483647;
    int has_filtered = 0;
    int count = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = x + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);

        vint32m1_t vmin_vec = __riscv_vredmin_vs_i32m1_i32m1(vs, vmax, vl);
        int chunk_min_any = __riscv_vmv_x_s_i32m1_i32(vmin_vec);
        if (chunk_min_any < min_any) {
            min_any = chunk_min_any;
        }

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vs, floor_value, vl);
        size_t chunk_cnt = __riscv_vcpop_m_b32(m_ge, vl);
        count += (int)chunk_cnt;

        if (chunk_cnt) {
            vint32m1_t vfiltered = __riscv_vmerge_vvm_i32m1(vmax, vs, m_ge, vl);
            vint32m1_t vmin_f = __riscv_vredmin_vs_i32m1_i32m1(vfiltered, vmax, vl);
            int chunk_min_f = __riscv_vmv_x_s_i32m1_i32(vmin_f);
            if (!has_filtered || chunk_min_f < min_filtered) {
                min_filtered = chunk_min_f;
                has_filtered = 1;
            }
        }

        i += (int)vl;
    }

    if (picked_count) {
        *picked_count = count;
    }
    return has_filtered ? min_filtered : min_any;
}
