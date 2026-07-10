/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1407
 * Dataset record id: teacher::codenet_329d49efa4c3c9c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_329d49efa4c3c9c5_simple_seed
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
int simple_seed(int *restrict a, int n, int target) {
    int score = 0;
    int same = 0;
    int onemore;
    do {
        onemore = 0;
        int i = 0;
        while (i < n) {
            int v = a[i];
            int hit = (v == target);
            score += hit;
            same = hit ? (same + 1) : 0;
            onemore |= hit;
            a[i] = hit ? (v ^ 1) : v;
            ++i;
        }
    } while (onemore);
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict a, int n, int target)
{
    if (n <= 0) return 0;

    const int32_t tgt = (int32_t)target;
    const int32_t rep = (int32_t)(target ^ 1);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcount = vzero;

    for (int i = 0; i < n; i += (int)vlmax) {
        int rem = n - i;
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(a + i), vlmax);
        vbool32_t hit = __riscv_vmseq_vx_i32m1_b32(va, tgt, vlmax);
        hit = __riscv_vmand_mm_b32(hit, active, vlmax);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(va, rep, hit, vlmax);
        __riscv_vse32_v_i32m1_m(active, (int32_t *)(a + i), vout, vlmax);

        vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, hit, vlmax);
        vcount = __riscv_vadd_vv_i32m1(vcount, vhit, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
