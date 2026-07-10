/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0729
 * Dataset record id: teacher::codenet_0c8f48d79ef55167_simple_seed::grounded_direct_v1
 * sample_id: codenet_0c8f48d79ef55167_simple_seed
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
int search(const int *map, int n){
    int count = 0;
    for (int i = 0; i < n; ++i){
        count += (map[i] != 0);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(const int *map, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t len = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(len);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    for (size_t i = 0; i < len; i += vl) {
        size_t remaining = len - i;
        vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(map + i), vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vl);
        vacc = __riscv_vadd_vv_i32m1_m(mask, vacc, inc, vl);
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t count;
    __riscv_vse32_v_i32m1(&count, vres, 1);
    return (int)count;
}
