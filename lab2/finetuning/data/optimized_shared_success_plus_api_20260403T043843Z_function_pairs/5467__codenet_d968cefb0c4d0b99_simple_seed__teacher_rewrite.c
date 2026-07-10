/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5467
 * Dataset record id: teacher::codenet_d968cefb0c4d0b99_simple_seed::grounded_direct_v1
 * sample_id: codenet_d968cefb0c4d0b99_simple_seed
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
int is_prime_from_array(const long long *arr, int idx) {
    long long x = arr[idx];
    int ret = (x >= 2);
    for (long long i = 2; i * i <= x; ++i) {
        ret = ret && (x % i != 0);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const long long *arr, int idx)
{
    int64_t x = (int64_t)arr[idx];
    if (x < 2) {
        return 0;
    }
    if ((x & 1) == 0) {
        return (x == 2);
    }

    uint64_t ux = (uint64_t)x;
    uint64_t hi = ux < 3037000499ULL ? ux : 3037000499ULL;
    uint64_t lo = 1, ans = 1;
    while (lo <= hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (mid <= ux / mid) {
            ans = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }

    uint64_t limit = ans;
    if (limit < 3) {
        return 1;
    }

    uint64_t d = 3;
    while (d <= limit) {
        uint64_t remaining = (limit - d) / 2 + 1;
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vstep = __riscv_vmul_vx_u64m1(vid, 2, vl);
        vuint64m1_t vdiv = __riscv_vadd_vx_u64m1(vstep, d, vl);

        vuint64m1_t vx = __riscv_vmv_v_x_u64m1(ux, vl);
        vuint64m1_t vrem = __riscv_vremu_vv_u64m1(vx, vdiv, vl);
        vbool64_t m_div = __riscv_vmseq_vx_u64m1_b64(vrem, 0, vl);

        if (__riscv_vfirst_m_b64(m_div, vl) >= 0) {
            return 0;
        }

        d += (uint64_t)vl * 2;
    }

    return 1;
}
