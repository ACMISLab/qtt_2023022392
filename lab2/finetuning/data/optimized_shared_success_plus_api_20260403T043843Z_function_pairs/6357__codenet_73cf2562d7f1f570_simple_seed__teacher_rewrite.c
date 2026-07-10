/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6357
 * Dataset record id: teacher::codenet_73cf2562d7f1f570_simple_seed::skeleton_first_v1
 * sample_id: codenet_73cf2562d7f1f570_simple_seed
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
void judge(int *a, int n){
    for (int i = 0; i < n; ++i) {
        int s = a[i];
        a[i] = (s == 2) || (s == 3) || (s > 3 && (s % 2 != 0) && (s % 3 != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void judge(int *a, int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *pin = (const int32_t *)(a + i);
        vint32m1_t vin = __riscv_vle32_v_i32m1(pin, vl);

        vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(vin, 2, vl);
        vbool32_t meq3 = __riscv_vmseq_vx_i32m1_b32(vin, 3, vl);
        vbool32_t mgt3 = __riscv_vmsgt_vx_i32m1_b32(vin, 3, vl);

        vint32m1_t vlowbit = __riscv_vand_vx_i32m1(vin, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlowbit, 0, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vin, 3, vl);
        vbool32_t mmod3 = __riscv_vmsne_vx_i32m1_b32(vrem3, 0, vl);

        vbool32_t mgt3_ok = __riscv_vmand_mm_b32(mgt3, modd, vl);
        mgt3_ok = __riscv_vmand_mm_b32(mgt3_ok, mmod3, vl);

        vbool32_t mout = __riscv_vmor_mm_b32(meq2, meq3, vl);
        mout = __riscv_vmor_mm_b32(mout, mgt3_ok, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vadd_vx_i32m1_m(mout, vout, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(a + i), vout, vl);

        i += (int)vl;
    }
}
