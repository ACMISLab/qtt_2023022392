/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5767
 * Dataset record id: teacher::codenet_eedcd66e89fcb523_simple_seed::grounded_direct_v1
 * sample_id: codenet_eedcd66e89fcb523_simple_seed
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
int is_prime_at(const int *arr, int idx)
{
    int p = arr[idx];
    if (p < 2) return 0;
    for (int i = 2; i * i <= p; ++i) if (p % i == 0) return 0;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_at(const int *arr, int idx)
{
    int p = arr[idx];
    if (p < 2) return 0;
    if ((p & 1) == 0) return p == 2;

    int limit = (int)__builtin_sqrt((double)p);
    while ((int64_t)(limit + 1) * (int64_t)(limit + 1) <= (int64_t)p) limit++;
    while ((int64_t)limit * (int64_t)limit > (int64_t)p) limit--;
    if (limit < 3) return 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 3; i <= limit;) {
        size_t remaining = (size_t)((limit - i) / 2 + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vdiv = __riscv_vmul_vx_u32m1(vid, 2u, vl);
        vdiv = __riscv_vadd_vx_u32m1(vdiv, (uint32_t)i, vl);

        vuint32m1_t vp = __riscv_vmv_v_x_u32m1((uint32_t)p, vl);
        vuint32m1_t rem = __riscv_vremu_vv_u32m1(vp, vdiv, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);

        vint32m1_t hits0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t hits = __riscv_vmerge_vxm_i32m1(hits0, 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, hits, vl);

        i += (int)(vl * 2);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, 1);
    return sum ? 0 : 1;
}
