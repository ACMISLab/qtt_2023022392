/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3286
 * Dataset record id: teacher::codenet_7c7f2a86b6b1d0ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_7c7f2a86b6b1d0ca_simple_seed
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
void filter_prime_candidates(const int *in, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int x = in[i];
        out[i] = (x == 2) || ((x > 2) && ((x % 2) != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void filter_prime_candidates(const int *in, int *out, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *pin = (const int32_t *)(in + i);
        vint32m1_t vx = __riscv_vle32_v_i32m1(pin, vl);

        vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);

        vbool32_t mgt2_odd = __riscv_vmand_mm_b32(mgt2, modd, vl);
        vbool32_t msel = __riscv_vmor_mm_b32(meq2, mgt2_odd, vl);

        vint32m1_t vy = __riscv_vmv_v_x_i32m1(0, vl);
        vy = __riscv_vadd_vx_i32m1_m(msel, vy, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vy, vl);

        i += (int)vl;
    }
}
