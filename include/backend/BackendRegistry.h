#pragma once

#include <iostream>

#include "backend/Backend.h"
#include <unordered_map>
#include <memory>
#include <string>

class BackendRegistry {
  	public:
        using BackendPtr = std::shared_ptr<TensorBackend>;

	private:
		static std::unordered_map<std::string, BackendPtr>& registry() {
            static std::unordered_map<std::string, BackendPtr> instance;
            return instance;
        }

        static std::string& active_backend() {
            static std::string name = "cpu";

            return name;
        }

    public:
		static void register_backend(const std::string& name, BackendPtr backend) {
            if(!backend) {
                throw std::invalid_argument("Cannot register a null backend");
            }
		    std::cout << "Registered backend: " << backend.get() << "\n";
            registry()[name] = std::move(backend);
        }

        static void set_active_backend(const std::string& name) {
            if (registry().find(name) == registry().end()) {
                throw std::invalid_argument("Backend not registered");
            }
		    active_backend() = name;
		}

        static void deregister_backend(const std::string& name) {
            registry().erase(name);
        }

		static TensorBackend* get_backend(const std::string& name) {
            return registry().at(name).get();
        }

        static TensorBackend* get_backend() {
            return get_backend(active_backend());
        }

        static void print_backends() {
            for (auto& backend : registry()) {
                std::cout << backend.first << "\n";
            }
        }

};
