/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4530
 * Dataset record id: teacher::codenet_aefe3ee9c2649c28_variant_a::grounded_direct_v1
 * sample_id: codenet_aefe3ee9c2649c28_variant_a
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
int stride_masked_prime_like_reduce(const int *a, int n, int stride, int *alive) {
    if (n <= 0 || stride <= 0) return 0;

    for (int i = 0; i < n; ++i) alive[i] = 1;
    if (n > 0) alive[0] = 0;
    if (n > 1) alive[1] = 0;

    for (int i = 2; i <= n / i; ++i) {
        if (!alive[i]) continue;
        for (int j = i * i; j < n; j += i) {
            int lane = (j / stride) & 1;
            if (lane == 0 || a[j] <= a[i]) alive[j] = 0;
        }
    }

    int sum = 0;
    int prev = -1;
    for (int i = 2; i < n; ++i) {
        if (alive[i]) {
            int gap = (prev < 0) ? stride : (i - prev);
            sum += a[i] * gap;
            prev = i;
        } else if (i % stride == 0) {
            sum -= a[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_masked_prime_like_reduce(const int *a, int n, int stride, int *alive)
{
    if (n <= 0 || stride <= 0) return 0;

    int i_init = 0;
    while (i_init < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i_init));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(alive + i_init, ones, vl);
        i_init += (int)vl;
    }
    if (n > 0) alive[0] = 0;
    if (n > 1) alive[1] = 0;

    for (int i = 2; i <= n / i; ++i) {
        if (!alive[i]) continue;

        int ai = a[i];
        int j = i * i;
        ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

        while (j < n) {
            int count = (n - 1 - j) / i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);

            vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)(a + j), byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, (uint32_t)j, vl);
            vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(vidx);

            vint32m1_t q = __riscv_vdiv_vx_i32m1(idx, stride, vl);
            vint32m1_t q1 = __riscv_vand_vx_i32m1(q, 1, vl);
            vbool32_t m_lane0 = __riscv_vmseq_vx_i32m1_b32(q1, 0, vl);
            vbool32_t m_ale = __riscv_vmsle_vx_i32m1_b32(va, ai, vl);
            vbool32_t m_zero = __riscv_vmor_mm_b32(m_lane0, m_ale, vl);

            if (__riscv_vfirst_m_b32(m_zero, vl) >= 0) {
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1_m(m_zero, (int32_t *)(alive + j), byte_stride, vzero, vl);
            }

            j += (int)vl * i;
        }
    }

    int sum = 0;
    int prev = -1;
    for (int pos = 2; pos < n; ++pos) {
        if (alive[pos]) {
            int gap = (prev < 0) ? stride : (pos - prev);
            sum += a[pos] * gap;
            prev = pos;
        } else if (pos % stride == 0) {
            sum -= a[pos];
        }
    }

    return sum;
}
