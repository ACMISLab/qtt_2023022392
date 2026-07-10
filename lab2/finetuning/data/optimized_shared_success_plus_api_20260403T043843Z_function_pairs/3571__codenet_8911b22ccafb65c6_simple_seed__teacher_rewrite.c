/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3571
 * Dataset record id: teacher::codenet_8911b22ccafb65c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_8911b22ccafb65c6_simple_seed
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
int solve(const int *x, const int *y, int *z, int n){
    int ans = 0;
    for(int i = 0; i < n; ++i){
        int v = x[i] + y[i];
        z[i] = v;
        ans += v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *x, const int *y, int *z, int n)
{
    if (n <= 0)
        return 0;

    const size_t n_u = (size_t)n;
    const size_t vl = __riscv_vsetvl_e32m4(n_u);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);

    size_t i = 0;
    for (; i + vl <= n_u; i += vl) {
        const int32_t *px = (const int32_t *)(x + i);
        const int32_t *py = (const int32_t *)(y + i);
        int32_t *pz = (int32_t *)(z + i);
        vint32m4_t vx = __riscv_vle32_v_i32m4(px, vl);
        vint32m4_t vy = __riscv_vle32_v_i32m4(py, vl);
        vint32m4_t vv = __riscv_vadd_vv_i32m4(vx, vy, vl);
        __riscv_vse32_v_i32m4(pz, vv, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vv, vl);
    }

    size_t remaining = n_u - i;
    if (remaining) {
        vbool8_t m = __riscv_vmsltu_vx_u32m4_b8(vid, remaining, vl);
        const int32_t *px = (const int32_t *)(x + i);
        const int32_t *py = (const int32_t *)(y + i);
        int32_t *pz = (int32_t *)(z + i);
        vint32m4_t vx = __riscv_vle32_v_i32m4_m(m, px, vl);
        vint32m4_t vy = __riscv_vle32_v_i32m4_m(m, py, vl);
        vint32m4_t vv = __riscv_vadd_vv_i32m4(vx, vy, vl);
        __riscv_vse32_v_i32m4_m(m, pz, vv, vl);
        vacc = __riscv_vadd_vv_i32m4_m(m, vacc, vv, vl);
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, init, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
