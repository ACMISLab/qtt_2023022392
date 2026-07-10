/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2880
 * Dataset record id: teacher::codenet_6a13489089425e04_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a13489089425e04_simple_seed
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
int prime(const int *x, const int *d, int *out, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        int xi = x[i];
        int di = d[i];
        int safe_di = di > 1 ? di : 2;
        int is_prime = (xi > 1) && (di > 1) && ((xi % safe_di) != 0);
        out[i] = is_prime;
        count += is_prime;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime(const int *x, const int *d, int *out, int n)
{
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *x32 = (const int32_t *)x;
    const int32_t *d32 = (const int32_t *)d;
    int32_t *out32 = (int32_t *)out;

    int i = 0;
    int tail_count = 0;
    int vlmax_i = (int)vlmax;

    for (; i + vlmax_i <= n; i += vlmax_i) {
        vint32m1_t vxv = __riscv_vle32_v_i32m1(x32 + i, vlmax);
        vint32m1_t vdv = __riscv_vle32_v_i32m1(d32 + i, vlmax);

        vbool32_t mx = __riscv_vmsgt_vx_i32m1_b32(vxv, 1, vlmax);
        vbool32_t md = __riscv_vmsgt_vx_i32m1_b32(vdv, 1, vlmax);
        vbool32_t mxd = __riscv_vmand_mm_b32(mx, md, vlmax);

        vint32m1_t vsafe = __riscv_vmax_vx_i32m1(vdv, 2, vlmax);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vxv, vsafe, vlmax);
        vbool32_t mr = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vlmax);
        vbool32_t mprime = __riscv_vmand_mm_b32(mxd, mr, vlmax);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vlmax), 1, mprime, vlmax);
        __riscv_vse32_v_i32m1(out32 + i, vout, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vlmax);
    }

    for (; i < n; ++i) {
        int xi = x[i];
        int di = d[i];
        int safe_di = (di > 1) ? di : 2;
        int is_prime = (xi > 1) && (di > 1) && ((xi % safe_di) != 0);
        out[i] = is_prime;
        tail_count += is_prime;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum) + tail_count;
}
