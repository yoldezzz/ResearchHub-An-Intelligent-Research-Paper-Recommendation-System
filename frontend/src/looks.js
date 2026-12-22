// One icon and one colour for each field and each occupation, used everywhere in the site.
import { Atom, BookOpen, Brain, BrainCircuit, Briefcase, Code2, Database, Dna, FlaskConical, Globe, GraduationCap, Leaf, Microscope, Network,
  Presentation, Sparkles, Stethoscope, Users } from "lucide-react";

const FIELDS = {
  "Software & Computer Systems": [Code2, 255], "Social Science, Education & HCI": [Users, 350], "Machine Learning & Statistics": [BrainCircuit, 295],
  "Systems Biology & Proteins": [FlaskConical, 165], "Genomes & Evolution": [Dna, 140], "Neuroscience": [Brain, 325],
  "Networks & Complex Systems": [Network, 215], "Web, Search & Text": [Globe, 235], "Gene Regulation & Disease": [Microscope, 20],
  "Physics & Optics": [Atom, 275], "Biological Databases & Ontologies": [Database, 190], "Ecology & Climate": [Leaf, 120],
};
export const look = (field) => { const [Icon, hue] = FIELDS[field] ?? [BookOpen, 180]; return { Icon, style: { "--h": hue } }; };

export const ROLES = [
  ["student", "Student", "I'm learning the basics", GraduationCap, 235], ["phd", "PhD student", "I'm working on a thesis", BookOpen, 295],
  ["researcher", "Researcher", "Research is my job", Microscope, 165], ["professor", "Professor", "I teach and publish", Presentation, 20],
  ["doctor", "Doctor", "I work in health", Stethoscope, 350], ["engineer", "Engineer", "I build things", Briefcase, 255],
  ["curious", "Just curious", "I read for pleasure", Sparkles, 75],
];
