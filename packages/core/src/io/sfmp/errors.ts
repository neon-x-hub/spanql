export class SelectivityValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SelectivityValidationError';
  }
}
