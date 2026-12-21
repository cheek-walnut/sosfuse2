#include <cstdio>
#include "layered_rayleigh.cu"
// Each input line: mode 0 (scattered) or 1 (direct) calls ray() for one ray with one sample on a constant
// field; mode 2 calls sunlight() for one point.
int main() {
    int mode;
    float radius, mix;
    if (scanf("%f %f", &radius, &mix) != 2)
        return 1;
    while (scanf("%d", &mode) == 1) {
        if (mode == 2) {
            int shells;
            float h, mu, edge[8], jump[8];
            if (scanf("%d %f %f", &shells, &h, &mu) != 3 || shells > 7)
                return 1;
            for (int i = 0; i <= shells; ++i)
                if (scanf("%f", &edge[i]) != 1)
                    return 1;
            for (int i = 0; i < shells; ++i)
                if (scanf("%f", &jump[i]) != 1)
                    return 1;
            printf("%.9g\n", sunlight(radius, h, mu, edge, jump, shells));
            continue;
        }
        float mu, w, top, az[2], cs[2];
        Quad sample, packed;
        if (scanf("%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f", &mu, &w, &top, &az[0], &az[1], &cs[0],
                  &cs[1], &sample.x, &sample.y, &sample.z, &sample.w, &packed.x, &packed.y, &packed.z,
                  &packed.w) != 15)
            return 1;
        const int off[2] = {0, 1};
        const float heights[2] = {0.f, top}, chi[2] = {0.f, 3.14159265f}, edge[2] = {0.f, top},
                    jump[1] = {0.f};
        const Quad field[4] = {packed, packed, packed, packed};
        const Quad q = ray(mode == 1, 0, 0, 0, &sample, off, &mu, &w, az, cs, heights, chi, 2, field, edge,
                           jump, 1, radius, mix);
        printf("%.9g %.9g %.9g %.9g\n", q.x, q.y, q.z, q.w);
    }
    return 0;
}
