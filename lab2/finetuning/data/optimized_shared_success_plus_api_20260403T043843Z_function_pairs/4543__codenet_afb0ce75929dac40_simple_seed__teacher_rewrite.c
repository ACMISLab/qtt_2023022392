/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4543
 * Dataset record id: teacher::codenet_afb0ce75929dac40_simple_seed::grounded_direct_v1
 * sample_id: codenet_afb0ce75929dac40_simple_seed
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
void normalize_mod_array(const long long *src, long long *dst, int n, long long mod) {
    int i = 0;
    while (i < n) {
        long long x = src[i] % mod;
        x += (x < 0) ? mod : 0;
        dst[i] = x;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_mod_array(const long long *src, long long *dst, int n, long long mod)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vsrc = __riscv_vle64_v_i64m1((const int64_t *)(src + i), vl);
        vint64m1_t vrem = __riscv_vrem_vx_i64m1(vsrc, (int64_t)mod, vl);

        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vrem, 0, vl);
        vint64m1_t vadd = __riscv_vadd_vx_i64m1(vrem, (int64_t)mod, vl);
        vint64m1_t vout = __riscv_vmerge_vvm_i64m1(vrem, vadd, mneg, vl);

        __riscv_vse64_v_i64m1((int64_t *)(dst + i), vout, vl);
        i += (int)vl;
    }
}
