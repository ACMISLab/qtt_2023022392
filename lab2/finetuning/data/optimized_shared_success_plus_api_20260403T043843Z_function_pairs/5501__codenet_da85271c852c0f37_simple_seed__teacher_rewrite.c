/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5501
 * Dataset record id: teacher::codenet_da85271c852c0f37_simple_seed::grounded_direct_v1
 * sample_id: codenet_da85271c852c0f37_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void check_prime_at_index(const long long *input, int *output, int idx) {
    long long i = input[idx];
    int is_prime = i >= 2;
    if (is_prime && i % 2 == 0 && i != 2) is_prime = 0;
    for (long long j = 3; is_prime && j * j <= i; j += 2) {
        if (i % j == 0) is_prime = 0;
    }
    output[idx] = is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void check_prime_at_index(const long long *input, int *output, int idx)
{
    int64_t n = (int64_t)input[idx];
    if (n < 2) {
        output[idx] = 0;
        return;
    }
    if (n == 2) {
        output[idx] = 1;
        return;
    }
    if ((n & 1) == 0) {
        output[idx] = 0;
        return;
    }

    int64_t limit = (int64_t)__builtin_sqrt((double)n);
    while ((limit + 1) > 0 && (limit + 1) <= n / (limit + 1)) {
        ++limit;
    }
    while (limit > n / limit) {
        --limit;
    }

    if (limit < 3) {
        output[idx] = 1;
        return;
    }

    size_t count = (size_t)(((limit - 3) >> 1) + 1);
    size_t vlmax = __riscv_vsetvl_e64m1(count);
    vbool64_t any_divides = __riscv_vmclr_m_b64(vlmax);

    int64_t d0 = 3;
    while (count) {
        size_t vl = __riscv_vsetvl_e64m1(count);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vstep = __riscv_vmul_vx_u64m1(vid, 2, vl);
        vuint64m1_t vdiv_u = __riscv_vadd_vx_u64m1(vstep, (uint64_t)d0, vl);
        vint64m1_t vdiv = __riscv_vreinterpret_v_u64m1_i64m1(vdiv_u);

        vint64m1_t vn = __riscv_vmv_v_x_i64m1(n, vl);
        vint64m1_t vrem = __riscv_vrem_vv_i64m1(vn, vdiv, vl);
        vbool64_t m = __riscv_vmseq_vx_i64m1_b64(vrem, 0, vl);
        any_divides = __riscv_vmor_mm_b64(any_divides, m, vl);

        d0 += (int64_t)(2 * (int64_t)vl);
        count -= vl;
    }

    unsigned long found = __riscv_vcpop_m_b64(any_divides, vlmax);
    output[idx] = (found == 0);
}
