/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4472
 * Dataset record id: teacher::codenet_ac61b75d6f948f27_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac61b75d6f948f27_simple_seed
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
int is_prime_from_array(const int *arr, int idx, int l) {
    int x = arr[idx];
    int is_prime = (x >= 2) && ((x == 2) || (x % 2 != 0));
    int has_divisor = 0;
    for (int i = 3; i <= l; i += 2) {
        has_divisor += (x % i == 0);
    }
    is_prime = is_prime && ((x == 2) || (has_divisor == 0));
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *arr, int idx, int l)
{
    int x = arr[idx];
    int is_prime = (x >= 2) && ((x == 2) || (x % 2 != 0));
    if (!is_prime) return 0;
    if (x == 2) return 1;
    if (l < 3) return 1;

    int total = ((l - 3) >> 1) + 1;
    size_t vl = __riscv_vsetvl_e32m1((size_t)total);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t voff2 = __riscv_vadd_vv_u32m1(vid, vid, vl);
    vuint32m1_t vx = __riscv_vmv_v_x_u32m1((uint32_t)x, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vacc = vzero;

    for (int p = 0; p < total; p += (int)vl) {
        size_t remaining = (size_t)(total - p);
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

        uint32_t base = (uint32_t)(3 + (p << 1));
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(voff2, base, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vx, vdiv, vl);

        vbool32_t m_div0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        m_div0 = __riscv_vmand_mm_b32(m_div0, m_valid, vl);

        vint32m1_t vflag = __riscv_vmerge_vvm_i32m1(vzero, vone, m_div0, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vflag, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t has_divisor = 0;
    (void)__riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&has_divisor, vred, 1);
    return has_divisor == 0;
}
