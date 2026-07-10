/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2918
 * Dataset record id: teacher::codenet_6bc0ad6b70b42737_simple_seed::grounded_direct_v1
 * sample_id: codenet_6bc0ad6b70b42737_simple_seed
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
char *to_mcxi(int a, char *res) {
    int b = 1000;
    int pos = 0;
    for (int i = 0; i < 4; ++i) {
        int k = a / b;
        if (k == 1) {
            res[pos++] = "mcxi"[i];
        } else if (k > 1) {
            res[pos++] = (char)('0' + k);
            res[pos++] = "mcxi"[i];
        }
        a -= k * b;
        b /= 10;
    }
    res[pos] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * to_mcxi(int a, char *res)
{
    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t va = __riscv_vmv_v_x_i32m1(a, vl);
    const int divs[4] = { 1000, 100, 10, 1 };
    vint32m1_t vdivs = __riscv_vle32_v_i32m1(divs, vl);
    vint32m1_t vq = __riscv_vdiv_vv_i32m1(va, vdivs, vl);
    vint32m1_t vrem10 = __riscv_vrem_vx_i32m1(vq, 10, vl);

    int k0 = __riscv_vmv_x_s_i32m1_i32(vq);
    int k1 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vrem10, 1, vl));
    int k2 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vrem10, 2, vl));
    int k3 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vrem10, 3, vl));

    int pos = 0;
    const char *sym = "mcxi";
    const int ks[4] = { k0, k1, k2, k3 };

    for (int i = 0; i < 4; ++i) {
        int k = ks[i];
        if (k == 1) {
            res[pos++] = sym[i];
        } else if (k > 1) {
            res[pos++] = (char)('0' + k);
            res[pos++] = sym[i];
        }
    }
    res[pos] = '\0';

    return res;
}
