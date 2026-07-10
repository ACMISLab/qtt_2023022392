/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0860
 * Dataset record id: teacher::codenet_14b02ee3fc25a833_simple_seed::grounded_direct_v1
 * sample_id: codenet_14b02ee3fc25a833_simple_seed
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
int generate(int *a, int n) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        int v = i & 1;
        a[i] = v;
        cnt += v;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int generate(int *a, int n)
{
    if (n <= 0) return 0;

    int32_t *a32 = (int32_t *)a;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        v = __riscv_vand_vx_u32m1(v, 1u, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(a32 + i), v, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, v, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_u32m1(&sum, red, vl1);
    return (int)sum;
}
