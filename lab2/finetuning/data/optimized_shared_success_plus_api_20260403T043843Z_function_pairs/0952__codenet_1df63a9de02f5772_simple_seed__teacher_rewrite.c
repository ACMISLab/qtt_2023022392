/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0952
 * Dataset record id: teacher::codenet_1df63a9de02f5772_simple_seed::grounded_direct_v1
 * sample_id: codenet_1df63a9de02f5772_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void partical_move(int (*restrict data)[5], int i, int n) {
    int write = n - 1;
    for (int read = n - 1; read >= 0; --read) {
        int v = data[read][i];
        int keep = (v != 0);
        int same_pos = (write == read);
        data[write][i] = keep ? v : data[write][i];
        data[read][i] = (keep && !same_pos) ? 0 : data[read][i];
        write -= keep;
    }
    for (int r = write; r >= 0; --r) {
        data[r][i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void partical_move(int (*restrict data)[5], int i, int n)
{
    if (n <= 0) return;

    const ptrdiff_t stride = (ptrdiff_t)(5 * (int)sizeof(int32_t));
    const ptrdiff_t neg_stride = -stride;
    int32_t *base_col = (int32_t *)&data[0][i];

    int write = n - 1;
    int read_end = n - 1;

    while (read_end >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(read_end + 1));

        const int32_t *read_ptr = base_col + (ptrdiff_t)read_end * 5;
        vint32m1_t v = __riscv_vlse32_v_i32m1(read_ptr, neg_stride, vl);

        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t k = __riscv_vcpop_m_b32(m, vl);
        if (k != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m, vl);
            size_t vl_store = __riscv_vsetvl_e32m1(k);
            int32_t *write_ptr = base_col + (ptrdiff_t)write * 5;
            __riscv_vsse32_v_i32m1(write_ptr, neg_stride, packed, vl_store);
            write -= (int)k;
        }

        read_end -= (int)vl;
    }

    if (write >= 0) {
        int pos = 0;
        while (pos <= write) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(write - pos + 1));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(base_col + (ptrdiff_t)pos * 5, stride, z, vl);
            pos += (int)vl;
        }
    }
}
