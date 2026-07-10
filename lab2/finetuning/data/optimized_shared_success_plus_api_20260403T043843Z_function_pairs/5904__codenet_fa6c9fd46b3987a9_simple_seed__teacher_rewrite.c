/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5904
 * Dataset record id: teacher::codenet_fa6c9fd46b3987a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa6c9fd46b3987a9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int is_prime_cached(int n, int *restrict f) {
    int has_divisor = 0;
    for (int i = 2; i <= n / i; ++i) {
        has_divisor |= (n / i == (double)n / (double)i);
    }
    f[n] = has_divisor ? 0 : 1;
    return f[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_cached(int n, int *restrict f)
{
    int has_divisor = 0;

    int limit = 0;
    if (n >= 2) {
        int lo = 1;
        int hi = 46340;
        while (lo <= hi) {
            int mid = lo + ((hi - lo) >> 1);
            if (mid <= n / mid) {
                limit = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }

    for (int i = 2; i <= limit; ) {
        size_t remaining = (size_t)(limit - i + 1);
        size_t vl = __riscv_vsetvl_e64m1(remaining);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vd = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);

        vbool64_t all = __riscv_vmsne_vx_u64m1_b64(vd, 0u, vl);
        vfloat64m1_t vdn = __riscv_vfcvt_f_xu_v_f64m1_rm_mu(
            all, __riscv_vfmv_v_f_f64m1(0.0, vl), vd, 0, vl);
        vfloat64m1_t vn = __riscv_vfmv_v_f_f64m1((double)n, vl);
        vfloat64m1_t q = __riscv_vfdiv_vv_f64m1(vn, vdn, vl);

        vint64m1_t qi = __riscv_vfcvt_rtz_x_f_v_i64m1_mu(all, __riscv_vmv_v_x_i64m1(0, vl), q, vl);
        vfloat64m1_t qf =
            __riscv_vfcvt_f_x_v_f64m1_rm_mu(all, __riscv_vfmv_v_f_f64m1(0.0, vl), qi, 0, vl);
        vbool64_t is_int = __riscv_vmfeq_vv_f64m1_b64(q, qf, vl);
        if (__riscv_vfirst_m_b64(is_int, vl) >= 0) {
            has_divisor = 1;
            break;
        }

        i += (int)vl;
    }

    f[n] = has_divisor ? 0 : 1;
    return f[n];
}
