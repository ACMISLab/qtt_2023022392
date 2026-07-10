/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1288
 * Dataset record id: teacher::codenet_2de2b8c892e72145_simple_seed::grounded_direct_v1
 * sample_id: codenet_2de2b8c892e72145_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int clear_map_cells(unsigned char *map, int w, int h) {
    int i = 0;
    int n = w * h;
    int cleared = 0;
    while (i < n) {
        unsigned char v = map[i];
        cleared += (v != 0);
        map[i] = 0;
        i++;
    }
    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_map_cells(unsigned char *map, int w, int h)
{
    int n = w * h;
    if (n <= 0) return 0;

    const size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(map + i), vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);
        vacc = __riscv_vadd_vx_u32m4_m(m, vacc, (uint32_t)1, vl);

        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(map + i), vz, vl);

        i += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, vl1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vacc, vinit, vlmax);
    uint32_t red_out[1];
    __riscv_vse32_v_u32m1(red_out, red, vl1);
    return (int)red_out[0];
}
