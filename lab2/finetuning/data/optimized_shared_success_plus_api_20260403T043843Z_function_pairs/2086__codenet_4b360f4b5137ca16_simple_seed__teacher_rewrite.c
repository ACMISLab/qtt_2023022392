/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2086
 * Dataset record id: teacher::codenet_4b360f4b5137ca16_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b360f4b5137ca16_simple_seed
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
int generate_poloc(int *restrict poloc, int *restrict poloc_odd, int *restrict poloc_odd_count) {
    int n = 1;
    int count = 0;
    int odd_count = 0;
    int a = n * (n + 1) * (n + 2) / 6;

    while (a <= 1000000) {
        poloc[count] = a;
        poloc_odd[odd_count] = a;
        odd_count += (a & 1);
        ++count;
        ++n;
        a = n * (n + 1) * (n + 2) / 6;
    }

    *poloc_odd_count = odd_count;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int generate_poloc(int *restrict poloc, int *restrict poloc_odd, int *restrict poloc_odd_count)
{
    int n = 1;
    int count = 0;
    int odd_count = 0;
    const uint32_t limit = 1000000u;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)256);
    uint32_t last = 0;

    while (1) {
        size_t vl = vlmax;

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vn = __riscv_vadd_vx_u32m1(vid, (uint32_t)n, vl);
        vuint32m1_t vn1 = __riscv_vadd_vx_u32m1(vn, 1u, vl);
        vuint32m1_t vn2 = __riscv_vadd_vx_u32m1(vn, 2u, vl);

        vuint32m1_t prod = __riscv_vmul_vv_u32m1(vn, vn1, vl);
        prod = __riscv_vmul_vv_u32m1(prod, vn2, vl);
        vuint32m1_t va = __riscv_vdivu_vx_u32m1(prod, 6u, vl);

        vbool32_t too_big = __riscv_vmsgtu_vx_u32m1_b32(va, limit, vl);
        long first_big = __riscv_vfirst_m_b32(too_big, vl);
        if (first_big == 0) {
            break;
        }

        size_t m = (first_big < 0) ? vl : (size_t)first_big;
        __riscv_vse32_v_u32m1((uint32_t *)(poloc + count), va, m);
        last = (uint32_t)poloc[count + (int)m - 1];

        vuint32m1_t vodd = __riscv_vand_vx_u32m1(va, 1u, m);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, m);
        unsigned long odd_in_chunk = __riscv_vcpop_m_b32(modd, m);
        if (odd_in_chunk) {
            vuint32m1_t vpack = __riscv_vcompress_vm_u32m1(va, modd, m);
            __riscv_vse32_v_u32m1((uint32_t *)(poloc_odd + odd_count), vpack, (size_t)odd_in_chunk);
            odd_count += (int)odd_in_chunk;
        }

        count += (int)m;
        n += (int)m;

        if (first_big >= 0) {
            break;
        }
    }

    if ((last & 1u) == 0u) {
        poloc_odd[odd_count] = (int)last;
    }
    *poloc_odd_count = odd_count;
    return count;
}
