/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2541
 * Dataset record id: teacher::codenet_5b8ef46568ebd2c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_5b8ef46568ebd2c7_simple_seed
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
void square_mod_array(const long long *input, long long *output, int n, long long mod){
    int i = 0;
    while (i < n) {
        long long x = input[i];
        output[i] = (x * x) % mod;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void square_mod_array(const long long *input, long long *output, int n, long long mod)
{
    if (n <= 0) {
        return;
    }

    const int64_t *in = (const int64_t *)input;
    int64_t *out = (int64_t *)output;
    const int64_t mod_s = (int64_t)mod;
    size_t i = 0;
    size_t n_s = (size_t)n;

    while (i < n_s) {
        size_t vl = __riscv_vsetvl_e64m4(n_s - i);
        vint64m4_t vx = __riscv_vle64_v_i64m4(in + i, vl);
        vint64m4_t vxx = __riscv_vmul_vv_i64m4(vx, vx, vl);
        vint64m4_t vy = __riscv_vrem_vx_i64m4(vxx, mod_s, vl);
        __riscv_vse64_v_i64m4(out + i, vy, vl);
        i += vl;
    }
}
