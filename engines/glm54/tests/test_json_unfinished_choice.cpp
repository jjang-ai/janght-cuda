// CPU only. Build with c++ -std=c++17 engines/glm54/tests/test_json_unfinished_choice.cpp
#include "../include/glm54_json_fsm.h"
#include <cstdio>

int main() {
    int failures = 0;
    auto check = [&](const std::string& schema, const std::string& answer, bool expected) {
        auto compiled = glm54::json_fsm::CompiledSchema::compile(schema);
        if (!compiled || glm54::json_fsm::JsonFsmSession::validate_json(*compiled, answer) != expected) {
            std::fprintf(stderr, "%s should be %s for %s\n", answer.c_str(),
                         expected ? "accepted" : "refused", schema.c_str());
            ++failures;
        }
    };

    // After "1", the choice 100 isn't finished but the choice 1 is.
    for (const char* choice : {"anyOf", "oneOf"}) {
        const std::string start = std::string("{\"") + choice + "\":[";
        for (const char* choices : {R"({"enum":[100]},{"enum":[1]}]})", R"({"enum":[1]},{"enum":[100]}]})"}) {
            check(start + choices, "1", true);
            check(start + choices, "10", false);
            check(start + choices, "100", true);
        }
    }

    // The first choice isn't finished, and the other two both match.
    check(R"({"oneOf":[{"enum":[100]},{"enum":[1]},{"enum":[1,2]}]})", "1", false);
    check(R"({"oneOf":[{"enum":[100]},{"enum":[1]},{"enum":[1,2]}]})", "2", true);

    // Each row needs a status as well as either a code or a nonempty list of names.
    const std::string row = R"({
        "type":"object","required":["status"],"additionalProperties":false,
        "properties":{"status":{"enum":["ok","retry"]},"code":{"type":"integer"},
                      "names":{"type":"array","items":{"type":"string"},"minItems":1}},
        "anyOf":[{"required":["code"]},{"required":["names"]}]
    })";
    check(row, R"({"status":"ok","code":5})", true);
    check(row, R"({"names":["one"],"status":"retry","code":0})", true);
    check(row, R"({"code":5})", false);
    check(row, R"({"status":"ok"})", false);
    check(row, R"({"code":"5","status":"ok"})", false);
    check(row, R"({"code":5,"status":"unknown"})", false);
    check(row, R"({"names":[],"status":"retry"})", false);
    check(row, R"({"extra":0,"code":5,"status":"ok"})", false);
    const auto list = R"({"type":"array","items":)" + row + "}";
    check(list, R"([{"names":["one"],"status":"retry"},{"code":2,"status":"ok"}])", true);
    check(list, R"([{"code":2,"status":"ok"},{"names":["one"]}])", false);

    const std::string place = R"({"type":"object","properties":{"y":{},"label":{},"x":{}},
        "anyOf":[{"required":["x","y"]},{"required":["label"]}]})";
    check(place, "{}", false);
    check(place, R"({"x":1})", false);
    check(place, R"({"y":2,"x":1})", true);
    check(place, R"({"label":"A","extra":1})", true);
    // A previously ignored field schema may use a type the compiler doesn't support.
    check(R"({"type":"object","properties":{"x":{"type":"custom"}},"anyOf":[{"required":["x"]}]})",
          R"({"x":1})", true);
    return failures != 0;
}
