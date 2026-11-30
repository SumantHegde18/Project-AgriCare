package com.fieldwise.farmingassistant.controller;

import org.springframework.stereotype.Controller;
import org.springframework.web.bind.annotation.GetMapping;

/**
 * Module 2 — Serves the AgriCare homepage.
 */
@Controller
public class HomeController {

    @GetMapping("/")
    public String home() {
        return "index";   // resolves to src/main/resources/templates/index.html
    }
}
