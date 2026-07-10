/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1359
 * Dataset record id: teacher::codenet_30da039f21c7189b_simple_seed::grounded_direct_v1
 * sample_id: codenet_30da039f21c7189b_simple_seed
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
int bfs_grid_distance(const char *m, int *d, int W, int H, int goal, int *q) {
    int n = W * H;
    int i = 0;
    while (i < n) {
        d[i] = -1;
        i++;
    }
    int head = 0, tail = 0;
    d[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
        int p = q[head++];
        if (p == goal) break;
        int x = p % W;
        int y = p / W;
        for (int j = 0; j < 4; j++) {
            int nx = x + (j == 0) - (j == 1);
            int ny = y + (j == 2) - (j == 3);
            int ni = ny * W + nx;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H && m[ni] != 'X' && d[ni] < 0) {
                d[ni] = d[p] + 1;
                q[tail++] = ni;
            }
        }
    }
    return d[goal];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_grid_distance(const char *m, int *d, int W, int H, int goal, int *q) {
    int n = W * H;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)d + i, vneg1, vl);
        i += (int)vl;
    }

    int head = 0, tail = 0;
    d[0] = 0;
    q[tail++] = 0;

    while (head < tail) {
        int p = q[head++];
        if (p == goal) break;
        int x = p % W;
        int y = p / W;
        uint32_t nb[4];
        uint8_t vld[4];

        vld[0] = (uint8_t)(x + 1 < W);
        nb[0] = vld[0] ? (uint32_t)(p + 1) : 0u;

        vld[1] = (uint8_t)(x > 0);
        nb[1] = vld[1] ? (uint32_t)(p - 1) : 0u;

        vld[2] = (uint8_t)(y + 1 < H);
        nb[2] = vld[2] ? (uint32_t)(p + W) : 0u;

        vld[3] = (uint8_t)(y > 0);
        nb[3] = vld[3] ? (uint32_t)(p - W) : 0u;

        size_t vl = __riscv_vsetvl_e32m4(4);
        vuint32m4_t vni = __riscv_vle32_v_u32m4(nb, vl);

        vuint8m1_t vvalid_u8 = __riscv_vle8_v_u8m1(vld, vl);
        vbool8_t m_valid = __riscv_vmsne_vx_u8m1_b8(vvalid_u8, 0, vl);

        vuint32m4_t vni_bytes = __riscv_vsll_vx_u32m4(vni, 2, vl);
        vint32m4_t vd = __riscv_vluxei32_v_i32m4((const int32_t *)d, vni_bytes, vl);

        vuint8m1_t vm = __riscv_vluxei32_v_u8m1((const uint8_t *)m, vni, vl);

        vbool8_t m_open = __riscv_vmsne_vx_u8m1_b8(vm, (uint8_t)'X', vl);
        vbool8_t m_unvis = __riscv_vmslt_vx_i32m4_b8(vd, 0, vl);

        vbool8_t m_ok = __riscv_vmand_mm_b8(m_valid, m_open, vl);
        m_ok = __riscv_vmand_mm_b8(m_ok, m_unvis, vl);

        size_t cnt = __riscv_vcpop_m_b8(m_ok, vl);
        if (cnt) {
            int dist = d[p] + 1;
            vint32m4_t vdist = __riscv_vmv_v_x_i32m4(dist, vl);
            __riscv_vsuxei32_v_i32m4_m(m_ok, (int32_t *)d, vni_bytes, vdist, vl);

            vuint32m4_t vpacked = __riscv_vcompress_vm_u32m4(vni, m_ok, vl);
            __riscv_vse32_v_u32m4((uint32_t *)(q + tail), vpacked, cnt);
            tail += (int)cnt;
        }
    }

    return d[goal];
}
