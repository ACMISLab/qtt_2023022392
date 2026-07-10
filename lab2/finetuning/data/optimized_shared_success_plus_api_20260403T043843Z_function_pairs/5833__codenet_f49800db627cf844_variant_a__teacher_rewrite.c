/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5833
 * Dataset record id: teacher::codenet_f49800db627cf844_variant_a::grounded_direct_v1
 * sample_id: codenet_f49800db627cf844_variant_a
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
int count_strided_quad_matches(const int *arr, int len, int stride, int target, int *hit_index, int hit_cap) {
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i + 3 * stride < len; ++i) {
        int sum = *(arr + i) + *(arr + i + stride) + *(arr + i + 2 * stride) + *(arr + i + 3 * stride);
        if (sum == target) {
            if (hit_index != 0 && total < hit_cap) {
                hit_index[total] = i;
            }
            total++;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_matches(const int *arr, int len, int stride, int target, int *hit_index, int hit_cap)
{
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    long long bound_ll = (long long)len - 3LL * (long long)stride;
    if (bound_ll <= 0) {
        return 0;
    }
    int bound = (int)bound_ll;

    const int32_t *base = (const int32_t *)arr;
    const size_t vl_max = __riscv_vsetvl_e32m1((size_t)bound);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl_max);

    int stored = 0;

    for (int i = 0; i < bound;) {
        size_t remaining = (size_t)(bound - i);
        size_t vl = remaining;
        if (vl > vl_max) {
            vl = vl_max;
        }
        vl = __riscv_vsetvl_e32m1(vl);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(base + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(base + i + stride, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(base + i + 2 * stride, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(base + i + 3 * stride, vl);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
        vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);

        if (hit_index != 0 && stored < hit_cap) {
            size_t mcount = __riscv_vcpop_m_b32(m, vl);
            size_t cap = (size_t)(hit_cap - stored);
            if (mcount != 0 && cap != 0) {
                size_t store_n = (mcount < cap) ? mcount : cap;

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vind =
                    __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                vuint32m1_t vpack = __riscv_vcompress_vm_u32m1(vind, m, vl);

                size_t vl_store = __riscv_vsetvl_e32m1(store_n);
                __riscv_vse32_v_u32m1((uint32_t *)(hit_index + stored), vpack,
                                      vl_store);
                stored += (int)store_n;
            }
        }

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl_max);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, vred, 1);
    return (int)total;
}
