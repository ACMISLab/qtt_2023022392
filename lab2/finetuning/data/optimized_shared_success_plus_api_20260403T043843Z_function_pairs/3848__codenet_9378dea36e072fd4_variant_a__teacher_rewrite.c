/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3848
 * Dataset record id: teacher::codenet_9378dea36e072fd4_variant_a::grounded_direct_v1
 * sample_id: codenet_9378dea36e072fd4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int test_partition_monotonic(int mask, const int *arr, int n) {
    int b = 0;
    int c = 0;
    for (int j = 0; j < n; ++j) {
        int val = *(arr + j);
        if ((mask >> j) & 1) {
            if (b > val) {
                return 0;
            }
            b = val;
        } else {
            if (c > val) {
                return 0;
            }
            c = val;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int test_partition_monotonic(int mask, const int *arr, int n)
{
    int b = 0;
    int c = 0;
    if (n <= 0) return 1;

    const uint32_t umask = (uint32_t)mask;

    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + j), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vshift = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        vuint32m1_t vun = __riscv_vmv_v_x_u32m1(umask, vl);
        vuint32m1_t vbit =
            __riscv_vand_vx_u32m1(__riscv_vsrl_vv_u32m1(vun, vshift, vl), 1u, vl);
        vbool32_t m1 = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
        size_t k1 = __riscv_vcpop_m_b32(m1, vl);

        if (k1) {
            vint32m1_t p1 = __riscv_vcompress_vm_i32m1(v, m1, vl);
            vint32m1_t p1_prev = __riscv_vslide1up_vx_i32m1(p1, b, k1);
            vbool32_t bad1 = __riscv_vmslt_vv_i32m1_b32(p1, p1_prev, k1);
            if (__riscv_vfirst_m_b32(bad1, k1) >= 0) return 0;
            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(p1, k1 - 1, k1);
            b = __riscv_vmv_x_s_i32m1_i32(vlast);
        }

        vbool32_t m0 = __riscv_vmnot_m_b32(m1, vl);
        size_t k0 = vl - k1;
        if (k0) {
            vint32m1_t p0 = __riscv_vcompress_vm_i32m1(v, m0, vl);
            vint32m1_t p0_prev = __riscv_vslide1up_vx_i32m1(p0, c, k0);
            vbool32_t bad0 = __riscv_vmslt_vv_i32m1_b32(p0, p0_prev, k0);
            if (__riscv_vfirst_m_b32(bad0, k0) >= 0) return 0;
            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(p0, k0 - 1, k0);
            c = __riscv_vmv_x_s_i32m1_i32(vlast);
        }

        j += (int)vl;
    }
    return 1;
}
