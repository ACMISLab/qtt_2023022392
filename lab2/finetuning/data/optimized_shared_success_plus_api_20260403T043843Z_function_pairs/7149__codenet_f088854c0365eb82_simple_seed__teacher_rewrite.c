/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7149
 * Dataset record id: teacher::codenet_f088854c0365eb82_simple_seed::grounded_direct_v1
 * sample_id: codenet_f088854c0365eb82_simple_seed
 * split: val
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
int isprime(const long long *arr, int idx) {
    long long val = arr[idx];
    int prime = val > 1;
    for (long long i = 2; i * i <= val; ++i) {
        prime = prime && (val % i != 0LL);
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isprime(const long long *arr, int idx)
{
    int64_t val = (int64_t)arr[idx];

    if (val <= 1)
        return 0;
    if (val <= 3)
        return 1;
    if ((val & 1LL) == 0)
        return 0;

    unsigned long long op = (unsigned long long)val;
    unsigned long long res = 0;
    unsigned long long one = 1ULL << 62;
    while (one > op)
        one >>= 2;
    while (one != 0) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    long long limit = (long long)res;

    for (unsigned long long i = 3; (long long)i <= limit; ) {
        unsigned long long remaining = ((unsigned long long)((long long)limit - (long long)i) >> 1) + 1ULL;
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vstep = __riscv_vmul_vx_u64m1(vid, 2ULL, vl);
        vuint64m1_t vdiv = __riscv_vadd_vx_u64m1(vstep, i, vl);
        vuint64m1_t vval = __riscv_vmv_v_x_u64m1((uint64_t)val, vl);

        vuint64m1_t vrem = __riscv_vremu_vv_u64m1(vval, vdiv, vl);
        vbool64_t m0 = __riscv_vmseq_vx_u64m1_b64(vrem, 0ULL, vl);
        long off = __riscv_vfirst_m_b64(m0, vl);
        if (off >= 0) {
            return 0;
        }

        i += 2ULL * (unsigned long long)vl;
    }

    return 1;
}
