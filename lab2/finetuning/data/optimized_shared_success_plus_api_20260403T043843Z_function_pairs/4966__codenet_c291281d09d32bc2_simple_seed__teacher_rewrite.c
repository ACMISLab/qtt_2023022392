/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4966
 * Dataset record id: teacher::codenet_c291281d09d32bc2_simple_seed::grounded_direct_v1
 * sample_id: codenet_c291281d09d32bc2_simple_seed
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
void mod_pow_batch_step(long long *res, long long *a, unsigned long long *n, int len, long long m) {
    int i = 0;
    while (i < len) {
        long long ai = a[i] % m;
        long long ri = res[i];
        unsigned long long ni = n[i];
        long long mul = (ri * ai) % m;
        res[i] = (ni & 1ULL) ? mul : ri;
        a[i] = (ai * ai) % m;
        n[i] = ni >> 1;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mod_pow_batch_step(long long *res, long long *a, unsigned long long *n, int len, long long m)
{
    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));

        vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)(a + i), vl);
        vint64m1_t vr = __riscv_vle64_v_i64m1((const int64_t *)(res + i), vl);
        vuint64m1_t vn = __riscv_vle64_v_u64m1((const uint64_t *)(n + i), vl);

        vint64m1_t vai = __riscv_vrem_vx_i64m1(va, (int64_t)m, vl);

        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vr, vai, vl);
        vint64m1_t vmul = __riscv_vrem_vx_i64m1(vprod, (int64_t)m, vl);

        vuint64m1_t vone = __riscv_vmv_v_x_u64m1(1, vl);
        vuint64m1_t vlsb = __riscv_vand_vv_u64m1(vn, vone, vl);
        vbool64_t modd = __riscv_vmsne_vx_u64m1_b64(vlsb, 0, vl);

        vint64m1_t vsq = __riscv_vmul_vv_i64m1(vai, vai, vl);
        vint64m1_t va_new = __riscv_vrem_vx_i64m1(vsq, (int64_t)m, vl);

        vuint64m1_t vn_new = __riscv_vsrl_vx_u64m1(vn, 1, vl);

        __riscv_vse64_v_i64m1((int64_t *)(a + i), va_new, vl);
        __riscv_vse64_v_u64m1((uint64_t *)(n + i), vn_new, vl);

        __riscv_vse64_v_i64m1((int64_t *)(res + i), vr, vl);
        __riscv_vse64_v_i64m1_m(modd, (int64_t *)(res + i), vmul, vl);

        i += (int)vl;
    }
}
